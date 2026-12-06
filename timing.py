import os, time, httpx
from dotenv import load_dotenv

load_dotenv()

PROVIDERS = [
    ("gemini", os.getenv("GEMINI_API_KEY"),
     "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
     "gemini-2.0-flash"),
    ("groq", os.getenv("GROQ_API_KEY"),
     "https://api.groq.com/openai/v1/chat/completions",
     "openai/gpt-oss-20b"),
    ("nvidia", os.getenv("NVIDIA_API_KEY"),
     "https://integrate.api.nvidia.com/v1/chat/completions",
     "meta/llama-3.1-70b-instruct"),
]

for name, key, url, model in PROVIDERS:
    if not key:
        print(name, "- no key")
        continue
    for i in range(3):
        start = time.time()
        try:
            r = httpx.post(
                url,
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model,
                      "messages": [{"role": "user", "content": f"Say hello {i}"}]},
                timeout=30,
            )
            print(name, "run", i + 1, "status", r.status_code,
                  "seconds", round(time.time() - start, 2))
        except Exception as e:
            print(name, "run", i + 1, "error", type(e).__name__)