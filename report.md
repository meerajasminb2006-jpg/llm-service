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
