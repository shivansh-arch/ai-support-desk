# AI Support Desk

Two AI agents for small online stores, built to be honest about what they don't know:

- **DocsBot** answers customer questions from the store's help pages, cites the passage behind every fact, and hands the customer to a person instead of guessing.
- **Triage Agent** reads support tickets, looks up orders, searches the help pages, and drafts replies. A rule layer it can't override decides what may be sent automatically.

**Live demo:** `https://ai-support-desk-gi1w.onrender.com` (a fictional stationery store, "Quillbrook")
**Triage demo:** `https://ai-support-desk-gi1w.onrender.com/triage`

> The store, its customers and its orders are fictional sample data.

## Results

Measured with the scripts in `eval/`, not estimated.

**Retrieval: does search find the right help page?** 29 customer questions, 9 help pages split into 38 chunks.

| Retriever | Right page ranked first | Right page in top 3 | MRR |
| --- | --- | --- | --- |
| Keyword only (BM25) | 72% | 90% | 0.80 |
| Hybrid (BM25 + embeddings, RRF) | 83% | 100% | 0.91 |

The hybrid version wins on paraphrases such as "how long till my package shows up" and "Can I call you?", which share no words with the help pages.

**When to hand off.** The cut-off for "not similar enough, ask a person" was calibrated on the same 29 questions plus 10 off-topic ones: a similarity of 0.60 keeps 28 of 29 real questions and rejects 9 of 10 off-topic ones. Questions that slip past it still face the LLM, which is told to answer `NO_ANSWER` when the passages don't cover the question.

**Triage.** The keyword-rules baseline scores 17/17 on category, priority and action, with 0 unsafe auto-replies and 0 missed escalations. Read that number skeptically: the same person wrote the rules and the labels while looking at the same 17 tickets, so it's a smoke test, not evidence. The honest number comes from a held-out set (see `OWN_THIS_CODE.md`, drill 7) and from running the AI agent: `python -m eval.run_triage_eval --llm`.

## How it works

```mermaid
flowchart LR
    W[Chat widget on any site] -->|POST /api/chat| API[FastAPI]
    D2[Triage dashboard] -->|POST /api/triage| API
    API --> G[Rate limit, daily LLM budget, cache]
    G --> B[DocsBot]
    G --> T[Triage Agent]
    B --> R[Hybrid retriever<br/>BM25 + embeddings, fused with RRF]
    B -->|numbered passages| L[LLM<br/>any OpenAI-compatible API]
    T -->|tool calls| L
    T --> O[(Orders)]
    T --> R
    T -->|proposed decision| P[Policy layer]
    P --> A[auto-reply / needs review / escalate]
```

### Design decisions

- **Two gates before an answer.** If retrieval finds nothing relevant, DocsBot hands off *without calling the LLM*: no cost, no chance to hallucinate. If it does call the LLM, the prompt allows only the numbered passages, and `NO_ANSWER` becomes a handoff too.
- **Citations are checked, not trusted.** A citation number that doesn't match a passage is stripped, and each source shown to the customer is the passage the model actually cited.
- **The LLM proposes, rules decide.** The triage agent's decision goes through `apply_policies`, which can only raise the action, never lower it: legal threats and chargebacks escalate, refunds above $100 need review, a draft that promises money back can't be auto-sent, angry customers get a person.
- **Privacy is enforced in the tool, not the prompt.** `lookup_order` always checks the ticket sender's email. The model can't pass a different one, so a ticket mentioning someone else's order number gets nothing back.
- **Provider-agnostic.** One thin wrapper over the OpenAI chat API works with Groq, Gemini, OpenAI or OpenRouter. The assistant's tool-call message is replayed exactly as received, which keeps provider extras such as Gemini's thought signatures intact.
- **Safe to leave public.** Per-client rate limits, a daily cap on LLM calls, and a cache so repeat questions cost nothing. When the cap is hit or the provider is down, the bot quotes the docs and triage falls back to keyword rules instead of erroring.
- **The widget can't break the host site.** It renders inside Shadow DOM, builds every message with DOM nodes instead of `innerHTML`, and needs one `<script>` tag.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                   # add LLM_API_KEY and LLM_MODEL
uvicorn app.main:app --reload
```

Open http://localhost:8000 for the store and chat, and http://localhost:8000/triage for the inbox. Without an API key the app runs in offline mode: the bot quotes the help pages and keyword rules triage the tickets.

The first start downloads a ~70 MB embedding model. Set `USE_DENSE=0` to skip it and use keyword search only.

## Tests and evals

```bash
pytest                                     # 82 tests, no network or API key needed
python -m eval.run_retrieval_eval --dense  # retrieval table above + hand-off calibration
python -m eval.run_triage_eval             # keyword-rules baseline
python -m eval.run_triage_eval --llm       # the AI agent (needs your key)
```

## Deploy for free on Render

1. Push this repo to GitHub.
2. In Render, choose **New**, then **Blueprint**, and pick the repo. `render.yaml` sets everything up on the free plan.
3. When Render asks, paste your `LLM_API_KEY` and `LLM_MODEL`.
4. Open the URL Render gives you and replace `YOUR-APP` at the top of this README.

Free Render services sleep after 15 minutes without traffic, and the first visit after that takes about a minute. Open the link yourself shortly before you send it to a client.

Any Docker host works too:

```bash
docker build -t ai-support-desk .
docker run -p 8000:8000 --env-file .env ai-support-desk
```

## Configuration

All settings are environment variables; see `.env.example`.

| Variable | Default | What it does |
| --- | --- | --- |
| `LLM_BASE_URL` | Groq | Any OpenAI-compatible endpoint |
| `LLM_API_KEY`, `LLM_MODEL` | empty | Both empty means offline mode |
| `LLM_DAILY_CALL_LIMIT` | 300 | LLM calls allowed per UTC day; cached answers don't count |
| `RATE_LIMIT_PER_MINUTE` | 30 | Requests per client IP per minute |
| `USE_DENSE` | 1 | Hybrid retrieval; 0 for keyword only |
| `MIN_BM25_SCORE`, `MIN_DENSE_SCORE` | 1.0, 0.6 | Retrieval gate; recalibrate with the eval script |
| `COMPANY_NAME`, `SUPPORT_EMAIL` | Quillbrook | Shown in answers and handoffs |
| `REFUND_REVIEW_LIMIT` | 100 | Refunds above this order total always need review |
| `CORS_ORIGINS` | `*` | Sites allowed to embed the widget |

## Adapting it for a client

1. Replace `data/docs/*.md` with the client's help pages, one markdown file per page with `##` sections.
2. Replace `OrderStore` in `app/orders.py` with a call to their system (for example the Shopify Admin API). Keep the email check.
3. Set `COMPANY_NAME`, `SUPPORT_EMAIL` and `CORS_ORIGINS` to their values, using their own API key.
4. Put 20 of their real questions in `eval/retrieval_questions.jsonl` and run the evals before launch.
5. Paste the widget tag into their site:

```html
<script src="https://ai-support-desk-gi1w.onrender.com/static/widget.js"
        data-company="Acme" data-email="help@acme.com"
        data-suggestions="Where is my order?|How do returns work?"></script>
```

## Project structure

```
app/
  ingest.py      markdown -> section chunks
  retrieval.py   BM25 (hand-written), embeddings, RRF fusion
  llm.py         OpenAI-compatible chat wrapper with tool calls
  docsbot.py     grounded answers, citation checks, handoff
  triage.py      agent loop, tools, policy layer, keyword baseline
  orders.py      order store with the email check
  guards.py      rate limiter, daily LLM budget, cache
  api.py         FastAPI routes; main.py is the entry point
  static/        demo store, embeddable widget.js, triage dashboard
data/            fictional help pages, orders and tickets
eval/            retrieval and triage evaluations
tests/           pytest suite
```

## Known limits

- Rate limits, the LLM budget and caches live in memory: they reset on restart and aren't shared between instances. Fine for a demo; use Redis for production.
- The prompt-injection check is a regex that catches obvious attempts only. The real protection is structural: the agent has no tool that moves money or changes an account.
- English only, and the triage baseline's 17/17 says little until it's tested on unseen tickets.
