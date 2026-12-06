# LLM Service (Lab 1, M1)

A FastAPI server that sends questions to AI models. If one model fails, it tries the next one (Gemini, then Groq, then NVIDIA). Repeated questions are answered from a cache.

Live URL: https://llm-service-7b0o.onrender.com
API docs: https://llm-service-7b0o.onrender.com/docs

## Endpoints

- POST /chat : body {"message": "..."} , streams the answer word by word
- POST /extract : body {"text": "Rahul paid 500 rupees on 3 Dec"} , returns {"name": "Rahul", "amount": 500, "date": "3 Dec"}

Example:

curl -X POST https://llm-service-7b0o.onrender.com/extract -H "Content-Type: application/json" -d '{"text": "Rahul paid 500 rupees on 3 Dec"}'

## Latency table

| Model | Run 1 (s) | Run 2 (s) | Run 3 (s) | Average (s) |
|---|---|---|---|---|
| Gemini | 0.59 | 0.47 | 0.56 | 0.54 (403 error, no answer) |
| Groq | 0.82 | 0.61 | 0.78 | 0.74 |
| NVIDIA | not tested | not tested | not tested | no API key |

Notes:
- Gemini returned 403 "free tier is not available for this project", so those times are the time to get the error, not to get an answer.
- NVIDIA was not tested because I did not have an API key.
- Because of this, the fallback router currently answers from Groq.

## Environment variables

GEMINI_API_KEY, GROQ_API_KEY, NVIDIA_API_KEY (set in Render, never in the repo)

## Run locally

pip install -r requirements.txt
python -m uvicorn main:app --reload

## Docker

docker build -t llm-service .
docker run -p 8000:8000 --env-file .env llm-service

## Deploy

Deployed on Render (free instance, Docker). The first request after 15 minutes of inactivity takes about 1 minute.