import json, os, time
import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()
KEY = os.getenv("NVIDIA_API_KEY")
if not KEY:
    raise SystemExit("NVIDIA_API_KEY is missing in .env")

MODEL = "nvidia/nemotron-3.5-embed-1b"
chunks = json.load(open("chunks.json", encoding="utf-8"))
vectors = []

for start in range(0, len(chunks), 32):
    batch = [c["text"] for c in chunks[start:start + 32]]
    for attempt in range(5):
        r = httpx.post(
            "https://integrate.api.nvidia.com/v1/embeddings",
            headers={"Authorization": f"Bearer {KEY}"},
            json={"model": MODEL, "input": batch, "input_type": "passage",
                  "encoding_format": "float"},
            timeout=90,
        )
        if r.status_code != 429:
            break
        print("limit hit, waiting...")
        time.sleep(30)
    if r.status_code != 200:
        raise SystemExit(f"Error {r.status_code}: {r.text[:400]}")
    vectors += [d["embedding"] for d in r.json()["data"]]
    print("done", len(vectors), "of", len(chunks))
    time.sleep(2)

np.save("vectors.npy", np.array(vectors, dtype="float32"))
print("saved vectors.npy", len(vectors), "x", len(vectors[0]))
