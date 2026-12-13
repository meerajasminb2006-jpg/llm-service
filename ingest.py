import base64, json, os, re, time
import httpx, pymupdf
from dotenv import load_dotenv

load_dotenv()
PDF = "docs/syllabus.pdf"
VISION_MODEL = "gemini-flash-latest"


def read_scan(page):
    image = base64.b64encode(page.get_pixmap(dpi=150).tobytes("png")).decode()
    r = httpx.post(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        headers={"Authorization": f"Bearer {os.getenv('GEMINI_API_KEY')}"},
        json={"model": VISION_MODEL, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Copy all text in this page exactly. Do not add anything."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
        ]}]},
        timeout=90,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def split(text, size=120, overlap=30):
    words = text.split()
    for start in range(0, len(words), size - overlap):
        yield " ".join(words[start:start + size])
        if start + size >= len(words):
            break


chunks = []


def add(body, page_no, section, kind):
    title_ok = len(re.findall(r"[A-Za-z]", section)) >= 3
    chunks.append({
        "source": "syllabus.pdf",
        "page": page_no,
        "section": section,
        "kind": kind,
        "text": f"syllabus.pdf | {section} | page {page_no}\n{body}",
        "needs_check": not title_ok,
    })


for page_no, page in enumerate(pymupdf.open(PDF), 1):
    text = page.get_text()
    if len(text.split()) < 20:
        print("page", page_no, "is a scan, asking Gemini...")
        for attempt in range(3):
            try:
                text = read_scan(page)
                break
            except Exception as e:
                print("Gemini error:", str(e)[:300])
                time.sleep(20)
        else:
            raise SystemExit("Scan page failed. Send a photo of this error.")
        print(text[:500])
        kind, tables = "scan", []
    else:
        tables = page.find_tables().tables
        kind = "text"

    lines = [l.strip() for l in text.splitlines() if l.strip()]
    section = lines[0][:80] if lines else ""

    if tables:
        for table in tables:
            add(table.to_markdown(), page_no, section, "table")
        boxes = [pymupdf.Rect(t.bbox) for t in tables]
        text = " ".join(
            b[4] for b in page.get_text("blocks")
            if not any(pymupdf.Rect(b[:4]).intersects(box) for box in boxes)
        )

    for piece in split(text):
        add(piece, page_no, section, kind)

with open("chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=1)

print("chunks:", len(chunks))
print("need a person to check:", sum(c["needs_check"] for c in chunks))
