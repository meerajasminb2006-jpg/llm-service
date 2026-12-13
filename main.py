import os, time, json, hashlib, httpx
from datetime import date as Date
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()

PROVIDERS = [
    {"name": "gemini", "key": os.getenv("GEMINI_API_KEY"),
     "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
     "model": "gemini-2.0-flash"},
    {"name": "groq", "key": os.getenv("GROQ_API_KEY"),
     "url": "https://api.groq.com/openai/v1/chat/completions",
     "model": "openai/gpt-oss-20b"},
    {"name": "nvidia", "key": os.getenv("NVIDIA_API_KEY"),
     "url": "https://integrate.api.nvidia.com/v1/chat/completions",
     "model": "nvidia/nemotron-3.5-super-vl-120b-a12b"},
]

ACTIVE = [p for p in PROVIDERS if p["key"]]

cache = {}


def make_key(*parts):
    return hashlib.md5("|".join(parts).encode()).hexdigest()


def call_llm(messages):
    errors = []
    for p in ACTIVE:
        try:
            start = time.time()
            r = httpx.post(
                p["url"],
                headers={"Authorization": f"Bearer {p['key']}"},
                json={"model": p["model"], "messages": messages},
                timeout=90,
            )
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
            return text, p["name"], round(time.time() - start, 2)
        except httpx.HTTPStatusError as e:
            errors.append(f"{p['name']}: {e.response.status_code} {e.response.text[:300]}")
        except Exception as e:
            errors.append(f"{p['name']}: {str(e)[:200]}")
    raise HTTPException(503, " | ".join(errors) or "No API keys loaded")


def stream_llm(messages):
    for p in ACTIVE:
        try:
            with httpx.stream(
                "POST",
                p["url"],
                headers={"Authorization": f"Bearer {p['key']}"},
                json={"model": p["model"], "messages": messages, "stream": True},
                timeout=20,
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
                        if delta:
                            yield delta
                return
        except Exception as e:
            print(p["name"], "failed:", e)
    yield "Error: all models failed"


class ChatReq(BaseModel):
    message: str


class ExtractReq(BaseModel):
    text: str


class Payment(BaseModel):
    name: str | None = None
    amount: float | None = None
    date: Date | None = None


@app.get("/")
def home():
    return {"status": "running"}


@app.post("/chat")
def chat(req: ChatReq):
    key = make_key("chat", req.message)
    if key in cache:
        return StreamingResponse(iter([cache[key]]), media_type="text/plain")

    def gen():
        full = ""
        for chunk in stream_llm([{"role": "user", "content": req.message}]):
            full += chunk
            yield chunk
        if full and not full.startswith("Error"):
            cache[key] = full

    return StreamingResponse(gen(), media_type="text/plain")


@app.post("/extract")
def extract(req: ExtractReq):
    today = Date.today().isoformat()
    key = make_key("extract", today, req.text)
    if key in cache:
        return cache[key]
    prompt = (
        f"Today's date is {today}. "
        "Extract name, amount (number) and date (YYYY-MM-DD) from this text. "
        "Use null for anything the text does not say. "
        'Reply with ONLY valid JSON like {"name":null,"amount":null,"date":null}. '
        f"Text: {req.text}"
    )
    text, model, secs = call_llm([{"role": "user", "content": prompt}])
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(text)
        data = Payment(**data).model_dump(mode="json")
    except (ValidationError, ValueError, TypeError) as e:
        raise HTTPException(422, f"Invalid data: {str(e)[:150]}")
    cache[key] = data
    return data

from rag import register
register(app, call_llm, cache)
