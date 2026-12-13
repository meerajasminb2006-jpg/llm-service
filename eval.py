import argparse, json, os, statistics, sys, time

import httpx

import main
from main import call_llm
main.ACTIVE[:] = [p for p in main.ACTIVE if p['name'] == 'nvidia']
import rag

JUDGE_MODEL = "openai/gpt-oss-120b"
PRICE_IN, PRICE_OUT = 0.075, 0.30  # USD per 1M tokens, Groq gpt-oss-20b
GATE = rag.MIN_SCORE
tokens = [0, 0]


def retry(job):
    for attempt in range(6):
        try:
            return job()
        except Exception as e:
            print("waiting 30s:", str(getattr(e, "detail", e))[:200])
            time.sleep(30)
    return job()


def counted(messages):
    result = call_llm(messages)
    tokens[0] += sum(len(m["content"]) for m in messages) // 4
    tokens[1] += len(result[0]) // 4
    return result


def judge(q, expected, answer):
    def job():
        r = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
            json={"model": JUDGE_MODEL, "messages": [{"role": "user", "content":
                "Does the answer contain the expected fact? Reply only YES or NO.\n"
                f"Question: {q}\nExpected: {expected}\nAnswer: {answer}"}]},
            timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    return "YES" in retry(job).upper()


def top_pages(question, mode):
    if mode == "baseline":
        return [rag.CHUNKS[i]["page"] for i in rag.vector_search(question, 5)]
    ranked = rag.rerank(question, rag.hybrid(question))[:5]
    return [rag.CHUNKS[i]["page"] for i, _ in ranked]


def run(rows, mode):
    rag.MIN_SCORE = GATE if mode == "improved" else -1e9
    tokens[0] = tokens[1] = 0
    s = dict(top5=0, cited=0, correct=0, idk_right=0, idk_wrong=0)
    times, failures = [], []
    cache = {}
    done = json.load(open('progress.json')) if os.path.exists('progress.json') else {}
    for n, row in enumerate(rows, 1):
        key = mode + '|' + row['question']
        if key in done:
            saved = done[key]
            for name, value in saved['add'].items():
                s[name] += value
            times.append(saved['time'])
            tokens[0] += saved['tokens'][0]
            tokens[1] += saved['tokens'][1]
            failures += saved['failures']
            continue
        before, used, failed = dict(s), list(tokens), len(failures)
        q, page = row["question"], row["page"]
        if page and page in retry(lambda: top_pages(q, mode)):
            s["top5"] += 1
        start = time.time()
        out = retry(lambda: rag.answer_question(
            q, [], counted, cache, improved=mode != "baseline"))
        times.append(time.time() - start)
        if page is None:
            ok = not out["found"]
            s["idk_right"] += ok
        else:
            s["idk_wrong"] += not out["found"]
            s["cited"] += any(c["page"] == page for c in out["citations"])
            ok = out["found"] and judge(q, row["expected"], out["answer"])
        s["correct"] += ok
        if not ok:
            failures.append(f"[{mode}] {q}\n  expected: {row['expected']} (p.{page})\n"
                            f"  got: {out['answer'][:250]}")
        done[key] = {'add': {k: s[k] - before[k] for k in s}, 'time': times[-1],
                     'tokens': [tokens[0] - used[0], tokens[1] - used[1]],
                     'failures': failures[failed:]}
        json.dump(done, open('progress.json', 'w'))
        print(mode, n, "/", len(rows), "OK" if ok else "FAIL")
        time.sleep(3)
    times.sort()
    answerable = sum(r["page"] is not None for r in rows)
    cost = (tokens[0] * PRICE_IN + tokens[1] * PRICE_OUT) / 1e6 / len(rows)
    s["score"] = s["correct"] / len(rows)
    s["cells"] = [
        f"{s['top5']}/{answerable}", f"{s['cited']}/{answerable}",
        f"{s['correct']}/{len(rows)}", f"{s['idk_right']}/{len(rows) - answerable}",
        f"{s['idk_wrong']}/{answerable}",
        f"{statistics.median(times):.1f} / {times[int(0.95 * (len(times) - 1))]:.1f}",
        f"{sum(tokens) // len(rows)} tokens, ${cost:.6f}"]
    return s, failures


parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=0)
parser.add_argument("--min-score", type=float, default=0.0)
args = parser.parse_args()

rows = json.load(open("golden.json", encoding="utf-8"))
if args.n:
    rows = [rows[i * len(rows) // args.n] for i in range(args.n)]
modes = ["improved"] if args.n else ["baseline", "hybrid+rerank", "improved"]
results = {m: run(rows, m) for m in modes}

names = ["Right page in top 5", "Right page cited", "Answer correct",
         "Correct \"I don't know\"", "Wrong \"I don't know\"",
         "Median / p95 seconds", "Tokens and cost per question"]
lines = ["# Eval report", "", "| Number | " + " | ".join(modes) + " |",
         "|---" * (len(modes) + 1) + "|"]
for i, name in enumerate(names):
    lines.append(f"| {name} | " + " | ".join(results[m][0]["cells"][i] for m in modes) + " |")
lines += ["", f"Gate limit: {GATE}. Judge: {JUDGE_MODEL}. Tokens are estimated "
          "(characters / 4). Price per 1M tokens: $0.075 input, $0.30 output "
          "(Groq gpt-oss-20b used as the reference paid price, source: https://groq.com/pricing). Writer: nvidia/nemotron-3.5-super-vl-120b-a12b.", "", "## Failures", "```"]
for m in modes:
    lines += results[m][1]
lines.append("```")
open("report.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")

score = results["improved"][0]["score"]
print("score:", round(score, 2))
sys.exit(0 if score >= args.min_score else 1)
