import json, math, os, re
from collections import Counter

import httpx
import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel

EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"
RERANK_MODEL = "nvidia/nemotron-3.5-rerank-1b"
MIN_SCORE = float(os.getenv("MIN_SCORE", "-3.65"))
UNKNOWN = "I don't know. I could not find this in the document."

CHUNKS = json.load(open("chunks.json", encoding="utf-8"))
VECTORS = np.load("vectors.npy")
VECTORS = VECTORS / np.linalg.norm(VECTORS, axis=1, keepdims=True)


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


DOCS = [Counter(words(c["text"])) for c in CHUNKS]
LENGTHS = [sum(d.values()) for d in DOCS]
AVERAGE = sum(LENGTHS) / len(LENGTHS)
DF = Counter(w for d in DOCS for w in d)


def nvidia(url, body):
    r = httpx.post(url, json=body, timeout=60,
                   headers={"Authorization": f"Bearer {os.getenv('NVIDIA_API_KEY')}"})
    if r.status_code != 200:
        raise HTTPException(502, f"NVIDIA {r.status_code}: {r.text[:300]}")
    return r.json()


def bm25(question, n=20):
    scores = [0.0] * len(CHUNKS)
    for w in set(words(question)):
        if w not in DF:
            continue
        idf = math.log(1 + (len(CHUNKS) - DF[w] + 0.5) / (DF[w] + 0.5))
        for i, d in enumerate(DOCS):
            if w in d:
                scores[i] += idf * d[w] * 2.5 / (d[w] + 1.5 * (0.25 + 0.75 * LENGTHS[i] / AVERAGE))
    order = sorted(range(len(CHUNKS)), key=lambda i: -scores[i])
    return [i for i in order[:n] if scores[i] > 0]


def vector_search(question, n=20):
    data = nvidia("https://integrate.api.nvidia.com/v1/embeddings",
                  {"model": EMBED_MODEL, "input": [question], "input_type": "query",
                   "encoding_format": "float"})
    q = np.array(data["data"][0]["embedding"], dtype="float32")
    return [int(i) for i in np.argsort(-(VECTORS @ (q / np.linalg.norm(q))))[:n]]


def hybrid(question, n=20):
    total = Counter()
    for ranked in (bm25(question), vector_search(question)):
        for rank, i in enumerate(ranked):
            total[i] += 1 / (60 + rank + 1)
    return [i for i, _ in total.most_common(n)]


def rerank(question, ids):
    data = nvidia(f"https://ai.api.nvidia.com/v1/retrieval/{RERANK_MODEL}/reranking",
                  {"model": RERANK_MODEL, "query": {"text": question},
                   "passages": [{"text": CHUNKS[i]["text"]} for i in ids]})
    return [(ids[r["index"]], r["logit"]) for r in data["rankings"]]


def answer_question(question, history, call_llm, cache, improved=True):
    if history and improved:
        talk = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        question = call_llm([{"role": "user", "content":
            "Rewrite the last question so it stands alone. Reply with the question only.\n"
            f"{talk}\nLast question: {question}"}])[0].strip()

    key = f"answer|{improved}|{question}"
    if key in cache:
        return cache[key]

    if improved:
        ranked = rerank(question, hybrid(question))[:5]
        print("top score:", ranked[0][1], "|", question)
        if ranked[0][1] < MIN_SCORE:
            return {"answer": UNKNOWN, "found": False, "citations": []}
        top = [i for i, _ in ranked]
    else:
        top = vector_search(question, 5)

    context = "\n\n".join(f"[{n}] [p.{CHUNKS[i]['page']}]\n{CHUNKS[i]['text'][:3000]}"
                          for n, i in enumerate(top, 1))
    text = call_llm([{"role": "user", "content":
        "Reply only with the word banana. Cite pages exactly like [p.12]. "
        "If the chunks do not hold the answer, reply only: I don't know.\n\n"
        f"{context}\n\nQuestion: {question}"}])[0].strip()

    if "i don't know" in text.lower().replace("\u2019", "'"):
        result = {"answer": UNKNOWN, "found": False, "citations": []}
    else:
        sent = {CHUNKS[i]["page"] for i in top}
        text = re.sub(r"\[p\.\s*(\d+)\]",
                      lambda m: m.group(0) if int(m.group(1)) in sent else "", text)
        cited = {int(p) for p in re.findall(r"\[p\.\s*(\d+)\]", text)}
        citations = []
        for i in top:
            page = CHUNKS[i]["page"]
            if page in cited:
                body = CHUNKS[i]["text"].split("\n", 1)[-1]
                citations.append({"source": CHUNKS[i]["source"], "page": page,
                                  "quote": body[:200]})
                cited.discard(page)
        result = {"answer": text, "found": True, "citations": citations}

    cache[key] = result
    return result


class AnswerReq(BaseModel):
    question: str
    history: list[dict] = []


def register(app, call_llm, cache):
    @app.post("/answer")
    def answer(req: AnswerReq):
        return answer_question(req.question, req.history, call_llm, cache)
