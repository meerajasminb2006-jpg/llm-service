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

## Lab 2: Chat with your document

Live endpoint: POST https://llm-service-7b0o.onrender.com/answer

### Pipeline
PDF -> parse (laptop) -> chunk (120 words, 30 overlap) -> embed (NVIDIA)
-> BM25 + vector search, RRF -> rerank -> gate -> answer with page citations

### Parser comparison
| Page type | Tool | What came out | What was wrong |
|---|---|---|---|
| Text | PyMuPDF | plain text | - |
| Table (p.3) | PyMuPDF | 1 table(s), 13 rows | also marks some bordered text pages as tables |
| Table (p.3) | pdfplumber | 1 table(s), 13 rows | not used in the final parser |
| Scan (p.2) | Gemini vision | nothing | 403, free tier not available |
| Scan (p.2) | Tesseract OCR | text of the page | used in the final parser |

The scan page was made by turning page 2 of the public syllabus into an image.

### Problems found and fixed
1. Groq refused a request as too large: each chunk is now cut to 3000 characters in the prompt.
2. Groq daily limit and a retired NVIDIA model: changed the model and made eval.py save its progress.
3. The gate never fired at -8: changed it to -3.65.

### Limits
The gate value was chosen on the same 30 questions and the margin is small.
Token counts are estimates. The golden set has no follow-up questions.

### CI
![green and red runs](ci.png)

# Eval report

| Number | baseline | hybrid+rerank | improved |
|---|---|---|---|
| Right page in top 5 | 22/24 | 23/24 | 23/24 |
| Right page cited | 17/24 | 21/24 | 22/24 |
| Answer correct | 28/30 | 29/30 | 30/30 |
| Correct "I don't know" | 6/6 | 6/6 | 6/6 |
| Wrong "I don't know" | 0/24 | 0/24 | 0/24 |
| Median / p95 seconds | 3.2 / 5.7 | 5.0 / 9.1 | 4.9 / 11.3 |
| Tokens and cost per question | 2164 tokens, $0.000164 | 2396 tokens, $0.000182 | 1882 tokens, $0.000143 |

Gate limit: -3.65. Judge: openai/gpt-oss-120b. Tokens are estimated (characters / 4). Price per 1M tokens: $0.075 input, $0.30 output (Groq gpt-oss-20b used as the reference paid price, source: https://groq.com/pricing). Writer: nvidia/nemotron-3.5-super-vl-120b-a12b.

## Failures
```
[baseline] Which regulation year does the B.E. CSE syllabus follow?
  expected: R-2021 (p.1)
  got: 2021 [p.15][p.3]
[baseline] What is the total number of periods for Professional English - I?
  expected: 60 (p.18)
  got: 45 [p.132]
[hybrid+rerank] Which unit of Professional English - I is called Expressions?
  expected: Unit V (p.18)
  got: [p.18]
```
