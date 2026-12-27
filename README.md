# TicketPilot - AI-Powered Support Ticket Triage Agent

Reads support tickets, calls tools, retrieves company policy (RAG) and drafts a cited reply.
All policies and orders are **fictional sample data**.

## Features
- Week 1 and 2 style basics: ticket loading, LLM, category, order lookup, refund check, escalation, multi-turn tool calling (max 5 rounds)
- Week 3: policy knowledge base, chunking, local embeddings, JSON cache, cosine similarity search, verified citations

## Architecture
```mermaid
flowchart TD
    T[Ticket] --> L[LLM]
    L -->|tool call| X[Tools]
    X --> L
    X --> S[search_policy_docs]
    K[knowledge_base] --> C[chunk_text] --> E[Embeddings + JSON cache] --> S
    L -->|final JSON| V[Citation check] --> R[Response]
```

## How it works
- **Knowledge base:** 6 policy files in `knowledge_base/`.
- **Chunking:** whole paragraphs are grouped into chunks of up to 300 words, tagged with file name and chunk ID.
- **Embeddings:** `BAAI/bge-small-en-v1.5` through fastembed. Free and local; downloads once.
- **Cache:** `embeddings_cache.json`, keyed by SHA-256 of model name and chunk text. It is created on the first run.
- **Search:** cosine similarity (dot product divided by vector lengths), highest first, top_k results.
- **Tool calling:** the LLM decides when to search; nothing is retrieved in advance.
- **Citations:** the LLM only returns chunk IDs. Code rejects IDs that were not retrieved and prints the real chunk text. This proves the source is real, not that every sentence of the reply is supported, so review replies.

## Setup (Windows PowerShell, Python 3.10+)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`

## Run
```powershell
python agent.py
python agent.py T001
```

## Test
```powershell
python -m unittest discover tests -v   # offline, fake model and LLM
python tests/live_check.py              # real model and LLM, needs .env
python agent.py T001                   # run twice: second run shows "New embeddings: 0"
```

## API configuration
Set `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL` in `.env`. Any OpenAI-compatible provider with tool calling works.

## Example output (format illustration, not a recorded run)
```
Ticket ID: T001
Suggested Category: refund
Tools Called: classify_ticket_category, lookup_order, search_policy_docs, check_refund_eligibility
Retrieved Policy Sources:
- refund_policy.txt [refund_policy_1] score=...
Policy Evidence:
...
Customer Reply:
...
```

## Push to GitHub
```powershell
git init
git add .
git status                 # make sure .env is NOT listed
git commit -m "Week 3: policy-grounded replies with RAG"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/TicketPilot.git
git push -u origin main
```
If you already have a Week 2 repo, copy these files into a new branch and compare before merging.
## Internship

This project was built during the remote [AI engineer internship](https://www.skill-me-intern.in/internships/ai-engineer?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe AI engineer internship](https://img.shields.io/static/v1?label=SkillMe&message=AI%20engineer%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=3741)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=3741
