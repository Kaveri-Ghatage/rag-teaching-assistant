# RAG-Based AI Teaching Assistant

![tests](https://github.com/Kaveri-Ghatage/rag-teaching-assistant/actions/workflows/tests.yml/badge.svg)

**IEEE Published Research | Kaggle Top 10% | GATE 2025**

Ask a question about lecture videos and get a short answer that points to the exact video and minute to watch. It uses hybrid retrieval (dense + keyword), a cross-encoder reranker, a confidence gate that refuses questions the course does not cover, and a local LLM (LLaMA 3.2 through Ollama).

**Origin:** This project extends the RAG teaching-assistant idea from CodeWithHarry's Sigma Web Development course. My additions: hybrid retrieval (FAISS + BM25 + Reciprocal Rank Fusion), cross-encoder reranking, a confidence gate for off-topic questions, a tool-calling agent, a LangGraph router behind the web API, an MCP server, and a reproducible evaluation (see Results).

## What it does

- Turns lecture videos into searchable passages (Whisper speech-to-text, then passages of about 60 words with timestamps).
- Answers in 1 or 2 short sentences and names the video, title and minute to watch, with the source passages shown below the answer.
- Says "the course does not seem to cover this" when the best passage is not relevant enough, instead of making something up.
- Everything runs locally (Ollama, FAISS, BM25); no paid API is needed.

## LangGraph router (used by the web API)

`graph_router.py` is a LangGraph state graph, and `POST /ask` in `api.py` sends every question through it.

| Route | When | What happens |
|---|---|---|
| `small_talk` | The message is only a greeting or thanks | Short reply, no search |
| `answer` | The best passage passes the confidence gate | The model answers from the passages; code adds the video and minute |
| `refuse` | The best passage scores below the gate | "Not covered" message, no model call |
| `error` | Search or model still fails after one retry | `/ask` returns HTTP 503 (the terminal version shows a polite message) |

The response includes the route taken, and the router logs the route and time. Run it in the terminal with `python graph_router.py`.

## Running it as a service

```
docker compose up --build
```

This starts Ollama, downloads both models once, and serves the app on http://localhost:8000.

| Feature | Behaviour |
|---|---|
| `GET /health` | The web server is running |
| `GET /ready` | Index files exist and Ollama has both models, otherwise HTTP 503 with the reason |
| Rate limit | 20 questions per minute per client by default (`RATE_LIMIT_PER_MINUTE`), then HTTP 429 |
| Request log | Every request is logged with an id, status and time; the id is returned as `X-Request-ID` |
| Container | Runs as a non-root user, with a health check |

GitHub Actions builds the image and checks that the container starts on every push. The rate limit is kept in memory, so it applies to one server process. There is no login, and the app has not been load tested or run with real users.

## Experiments

Changes that were tried, measured and not kept:

| Change | Result |
|---|---|
| Add video titles to BM25 and the reranker | 1,000 questions: Recall@1 40.9% to 41.2%, Recall@5 64.0% to 62.4% |
| Ask the model to admit when the text does not answer | Ignored on all 10 hand-checked questions |
| llama3.1:8b instead of llama3.2 | No clear gain on the same 10 questions |

The hand check showed that several wrong answers came from retrieval missing the right lecture, so retrieval is the next thing to improve.

## MCP server

`mcp_server.py` offers the lecture search as an MCP (Model Context Protocol) tool named `search_lectures`, so MCP clients can find it and call it over stdio.

```
python mcp_server.py
```

It was checked on a Colab T4 with a Python MCP client: the tool was listed and returned real lecture passages.

## Tool-calling agent

`agent.py` adds an agent on top of the pipeline. The model (LLaMA 3.2 through Ollama, using function calling) decides whether to call the `search_lectures` tool in `tools.py`. The tool runs the full hybrid retrieval and reranking pipeline. If the best reranker score is below -7.44, it returns `in_course: False` and the agent refuses. Otherwise the model answers only from the returned passages and cites the video number and timestamp.

```
pip install -r req_agent.txt
ollama pull llama3.2
ollama pull bge-m3
python agent.py
```

### Agent evaluation

A hand-written set of 10 questions (`eval_set.py`, run with `python eval_agent.py`, results in `eval_results.csv`) checks whether the agent routes each question correctly: in-course questions should find the topic, out-of-course questions should be refused, and greetings should use no tool.

| Version | In-course | Out-of-course | No tool | Overall |
|---|---|---|---|---|
| First version | 4/5 | 2/3 | 0/2 | 6/10 |
| Stricter system prompt | 5/5 | 3/3 | 0/2 | 8/10 |
| Plus a rule for greetings and thanks | 5/5 | 3/3 | 2/2 | 10/10 |

What this showed: retrieval and the confidence gate worked whenever the tool was called. The failures were the small 3B model choosing the wrong tool behaviour (skipping the tool, or searching the lectures for "Hi!"). Caveat: only 10 questions, written before tuning, so 10/10 is not a general accuracy claim. The result was 10/10 again after search switched to the merged passages. A larger 40-question set is next; the agent's answer text and timestamps are not scored by this test.

On a CPU-only laptop an answer takes about 2 to 3 minutes; the timings below were measured on a Colab T4 GPU.

## Data

18 lectures from the CodeWithHarry Sigma Web Development course (about 4.2 hours), transcribed with Whisper large-v2 (Hindi to English). That gives 7,252 transcript segments, which are merged into 1,222 overlapping passages of about 60 words. The lectures and their content belong to their creator; the transcripts here are used only to demonstrate the system.

## Architecture

```
Lecture videos -> FFmpeg audio -> Whisper large-v2 (Hindi -> English text with timestamps)
        |
7,252 short segments -> merged into 1,222 passages (~60 words, 20-word overlap)
        |
BGE-M3 embeddings (1024-dim) via Ollama
        |
   +----------------+----------------+
   |                                 |
FAISS IVF-Flat dense search    BM25 keyword search
   |                                 |
   +----------------+----------------+
                     |
       Reciprocal Rank Fusion (merges both ranked lists)
                     |
       Cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
                     |
       Confidence gate: best reranker score below -7.44 -> "not covered"
                     |
           LLaMA 3.2 (via Ollama) writes the answer
                     |
        Answer + video + minute + source passages
```

## Results

Everything below was measured on 1,000 paraphrased questions generated by llama3.2 from random transcript segments (seed 42; `eval_questions.json` is included, so the numbers can be reproduced). A "strict hit" means the passage that contains the source segment is in the top 5.

### 1. Retrieval quality (passages of about 60 words)

| Setup | Recall@1 | Recall@5 | MRR@5 | Recall@5 incl. neighbours |
|---|---|---|---|---|
| Dense only (FAISS) | 33.0% | 54.7% | 0.411 | 56.1% |
| Keyword only (BM25) | 22.7% | 38.8% | 0.281 | 40.4% |
| Hybrid (FAISS + BM25 + RRF) | 31.7% | 55.7% | 0.401 | 57.1% |
| Full pipeline (hybrid + rerank) | 40.9% | 64.0% | 0.495 | 64.8% |

The reranker is the largest gain (+8 points Recall@5 over hybrid). On the clearer questions (those that do not say "the author" or "this example", n=839) the full pipeline reaches 66.5% against 57.2% for dense only. The right lecture is among the top 5 results for 78.7% of questions (dense only: 73.0%); with only 18 lectures this is easier than it will be on a larger course.

### 2. What I found about chunking

The original chunks were single Whisper segments (median 6 words). On those, hybrid search was worse than dense search, and keyword search was weak because short chunks give BM25 almost nothing to match:

| Setup | Recall@5, 6-word segments | Recall@5, 60-word passages |
|---|---|---|
| Dense only | 50.8% | 54.7% |
| Keyword only | 26.0% | 38.8% |
| Hybrid | 49.1% | 55.7% |
| Full pipeline | 57.2% | 64.0% |

Merging into passages helped every setup and made hybrid better than dense. Caveat: a passage is a bigger target than a segment, so the strict numbers are not fully like-for-like. The fairer comparison, counting neighbouring segments as hits, goes from 59.9% to 64.8% for the full pipeline (about 5 points).

### 3. Failure analysis

The full pipeline missed 360 of 1,000 questions. Reading examples by hand (see `failure_cases_merged.md`) shows that many misses are not real failures:

- The question was generated from a filler segment with no content ("we will see all these things in the coming videos"), so no search could find it.
- The topic is repeated in the same lecture, and the retrieved passage is just as good as the expected one.
- The question is vague ("the author", "this example"), and the topic appears in several videos.

So 64.0% is a conservative figure. A cleaner test set of hand-written questions is future work.

### 4. Answer quality and refusing off-topic questions

Checked on 50 in-course and 15 out-of-course questions (`evaluate_answers.py`):

| Check | Result | Measured by |
|---|---|---|
| Answer cites a video that was actually retrieved | 94% (47/50) | text check |
| Answer supported by retrieved text | 58% (29/50) | llama3.2 as judge (indicative only) |
| Off-topic questions refused, prompt only | 40% (6/15) | llama3.2 as judge |
| Off-topic questions refused, with confidence gate | 80% (12/15) | llama3.2 as judge |
| Median time per answer (retrieval + generation, Colab T4) | 1.3 to 1.5 s | measured |

The confidence gate refuses when the best reranker score is below -7.44. The threshold was chosen as the 5th percentile of top scores on 200 in-course questions, so about 95% of in-course questions still get an answer. On separate off-topic sets it refused 85% (20 questions) and 87% (15 questions) by score alone. These off-topic sets are small, and about 5% of real in-course questions would be refused by mistake.

### 5. Speed

FAISS IVF-Flat is 57x faster than brute-force cosine search on the same data (11.95 ms to 0.21 ms per query on the original 7,252 vectors).

## Known limits

- Only 18 lectures; one course and one speaker.
- Test questions are LLM-generated, and some are poor (see failure analysis).
- The LLM judge in the answer check is the same small model that writes the answers.
- LLaMA 3.2 (3B) sometimes gives generic answers to vague questions.
- Retrieval sometimes returns the right topic from a different lecture.
- The agent evaluation has only 10 questions, and the agent is slow on CPU. Its cited timestamps are sometimes off (for example, a start time that does not match the retrieved passage); this is not measured yet.

## Tech stack

Whisper large-v2, BGE-M3 (Ollama), FAISS IVF-Flat, BM25 (rank_bm25), Reciprocal Rank Fusion, cross-encoder/ms-marco-MiniLM-L-6-v2 (sentence-transformers), LLaMA 3.2 (Ollama, function calling), LangGraph, MCP, FastAPI, LangChain, Docker, Python, pytest, GitHub Actions.

## Quick start

```
git clone https://github.com/Kaveri-Ghatage/rag-teaching-assistant.git
cd rag-teaching-assistant
pip install -r requirements.txt
ollama pull llama3.2
ollama pull bge-m3
uvicorn api:app --host 0.0.0.0 --port 8000     # open http://localhost:8000
```

Search uses the merged passages by default. Set `EMBEDDINGS_FILE` and `INDEX_FILE` to use other data, for example the original segments (`embeddings.joblib`, `faiss_index.bin`).

## Run the tests

```
pip install pytest langgraph mcp~=1.2 fastapi httpx requests pandas
python -m pytest -q
```

25 tests cover Reciprocal Rank Fusion, the router (including retry and failure handling), the `/ask` endpoint and the MCP server. They use a fake search and model, so they do not need the index or Ollama. They run on every push with GitHub Actions (`.github/workflows/tests.yml`). Behaviour with the real models is checked separately by the evaluation scripts and by hand.

## Reproduce the evaluation

```
EMBEDDINGS_FILE=embeddings_merged.joblib INDEX_FILE=faiss_index_merged.bin python evaluate_retrieval.py --n 1000
# original short segments, same questions
EMBEDDINGS_FILE=embeddings.joblib INDEX_FILE=faiss_index.bin python evaluate_retrieval.py --n 1000
EMBEDDINGS_FILE=embeddings_merged.joblib INDEX_FILE=faiss_index_merged.bin python evaluate_answers.py --n 50
python eval_agent.py                       # agent routing evaluation (10 questions)
```

## Author

Kaveri Anil Ghatage | [LinkedIn](https://linkedin.com/in/kaverighatage) | [GitHub](https://github.com/Kaveri-Ghatage)

## Achievements

- Kaggle Top 10%: ranked 367/3,724 | XGBoost + SMOTE | 0.89 AUC-ROC
- GATE 2025 qualified (ECE)
- IEEE published researcher 2025