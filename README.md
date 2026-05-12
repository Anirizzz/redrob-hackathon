# Resume Matching Engine

**Redrob AI Campus Hackathon — Individual Competition**

A TF-IDF based resume-to-job-description matching engine built in pure Python. No external libraries — only `math`, `re`, and `collections`.

## Problem

Given 10 noisy resume datasets and 3 job descriptions from Korean tech companies (Kakao, Naver, Line), rank the top 3 best-fit candidates per JD using cosine similarity.

## Pipeline

```
Raw Resumes → Normalize → Deduplicate → Build Vocabulary → TF-IDF Vectors
                                                                  │
Job Descriptions → Normalize → Binary Vectors ────────────────────┤
                                                                  ▼
                                                        Cosine Similarity
                                                                  │
                                                                  ▼
                                                        Top 3 Ranked Per JD
```

## How It Works

| Step | Description |
|------|-------------|
| **Normalization** | Split on commas, lowercase, map through SKILL_ALIASES (multi-word first) |
| **Deduplication** | Remove duplicate canonical skills per resume |
| **Vocabulary** | 48 unique skills from all resumes, sorted alphabetically |
| **TF-IDF** | TF = 1/N, IDF = ln(10/df), no smoothing |
| **JD Vectors** | Binary (1/0) over the same vocabulary |
| **Similarity** | Cosine = dot(A,B) / (‖A‖ × ‖B‖) |
| **Ranking** | Top 3 by descending score, ties broken alphabetically |

## Results

```
JD-1 — Kakao (ML Engineer)
Sneha Patel(0.57), Karan Mehta(0.53), Arjun Sharma(0.4)

JD-2 — Naver (Backend Engineer)
Rahul Gupta(0.81), Ananya Krishnan(0.28), Deepika Rao(0.19)

JD-3 — Line (Frontend Engineer)
Aditya Kumar(0.67), Priya Nair(0.58), Ananya Krishnan(0.35)
```

## Run

```bash
python resume_matcher.py
```

## Tech

- **Language:** Python 3
- **Libraries:** `math`, `re`, `collections` (standard library only)
- **No:** numpy, pandas, sklearn, or any external dependency
