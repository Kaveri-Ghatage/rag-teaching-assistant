"""
FastAPI service + small web page for the RAG teaching assistant.

Run (Ollama must be running with llama3.2 and bge-m3 pulled):
    uvicorn api:app --host 0.0.0.0 --port 8000
Then open http://localhost:8000 in a browser, or call the API:
    curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
         -d '{"question": "How do I create a link in HTML?"}'

On start-up the server loads the search index, the reranker and both Ollama models, so the first
question is not slow. Start-up takes a minute or more on a CPU-only laptop.
"""
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import List

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from graph_router import ask as run_graph, build_graph

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("router").setLevel(logging.INFO)
log = logging.getLogger("api")
log.setLevel(logging.INFO)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2")
EMBED_MODEL = "bge-m3"
# Most questions one client may ask per minute. 0 switches the limit off.
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MINUTE", "20"))
# A CPU-only laptop can need several minutes for a long answer, so the wait limit is generous.
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "600"))
# Keep the model in memory between questions, and cap the answer length (1 to 2 sentences is short).
LLM_KEEP_ALIVE = os.environ.get("LLM_KEEP_ALIVE", "30m")
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "100"))
# Only the best few passages go to the language model: a shorter prompt means a faster answer on a CPU.
PROMPT_PASSAGES = int(os.environ.get("PROMPT_PASSAGES", "3"))

# Confidence gate: if even the best passage scores below this reranker score, the course probably does
# not cover the question, so we say so without calling the language model. -7.44 is the 5th percentile
# of top reranker scores on 200 in-course test questions (calibrated on held-out data), so about 95%
# of in-course questions pass; see README for the measured effect on out-of-course questions.
REFUSE_BELOW = float(os.environ.get("REFUSE_BELOW", "-7.44"))
NOT_COVERED = ("The course does not seem to cover this question. "
               "Try asking about a topic from the lectures, for example HTML, CSS or JavaScript basics.")
SMALL_TALK_PROMPT = ("You are a friendly teaching assistant for a web development course. "
                     "Reply to this greeting or thanks in one short sentence: ")


def warm_up() -> None:
    """Load everything once at start-up. Failures are printed, not raised, so the server still starts."""
    try:
        from hybrid_retrieval import hybrid_retrieve

        hybrid_retrieve("warm up", dense_k=5, sparse_k=5, fused_k=5, final_k=1)
        print("[warm-up] search index and reranker loaded")
    except Exception as e:  # noqa: BLE001
        print(f"[warm-up] search not warmed up: {e}")
    try:
        requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": LLM_MODEL, "prompt": "Hi", "stream": False, "keep_alive": LLM_KEEP_ALIVE,
                  "options": {"num_predict": 1}},
            timeout=LLM_TIMEOUT,
        ).raise_for_status()
        print("[warm-up] language model loaded")
    except Exception as e:  # noqa: BLE001
        print(f"[warm-up] language model not warmed up: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("SKIP_WARMUP") != "1":
        warm_up()
    yield


app = FastAPI(title="RAG Teaching Assistant", version="1.0", lifespan=lifespan)


_recent = defaultdict(deque)  # client address -> times of its recent questions


def too_many_requests(client: str) -> bool:
    """Sliding one-minute window, kept in memory (enough for a single server process)."""
    now = time.monotonic()
    times = _recent[client]
    while times and now - times[0] > 60:
        times.popleft()
    if RATE_LIMIT and len(times) >= RATE_LIMIT:
        return True
    times.append(now)
    return False


@app.middleware("http")
async def limit_and_log(request: Request, call_next):
    """Rate-limit /ask, and log every request with an id that is also returned to the caller."""
    request_id = uuid.uuid4().hex[:8]
    start = time.time()
    client = request.client.host if request.client else "unknown"
    if request.url.path == "/ask" and too_many_requests(client):
        response = JSONResponse({"detail": "Too many questions. Please wait a minute."},
                                status_code=429, headers={"Retry-After": "60"})
    else:
        response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    log.info("id=%s %s %s status=%d seconds=%.2f", request_id, request.method,
             request.url.path, response.status_code, time.time() - start)
    return response


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(5, ge=1, le=10)


class Source(BaseModel):
    title: str
    number: str
    start: float
    end: float
    text: str


class Answer(BaseModel):
    answer: str
    sources: List[Source]
    latency_seconds: float
    route: str


def retrieve(question: str, top_k: int):
    from hybrid_retrieval import hybrid_retrieve  # lazy: loads the index on first use

    return hybrid_retrieve(question, dense_k=20, sparse_k=20, fused_k=15, final_k=top_k)


def is_covered(df) -> bool:
    """True if the best retrieved passage is relevant enough to answer from."""
    return float(df["rerank_score"].max()) >= REFUSE_BELOW


def build_prompt(question: str, df) -> str:
    passages = "\n\n".join(str(t) for t in df["text"].head(PROMPT_PASSAGES))
    return (
        "You are a teaching assistant for a web development course. Use only the lecture text below.\n\n"
        f"{passages}\n---------------------------------\n"
        f"Student question: {question}\n\n"
        "Answer in 1 or 2 short sentences, speaking directly to the student. "
        "Do not mention the video, the time, or the lecture text."
    )


def watch_line(df) -> str:
    """The video and minute to watch, written by code from the best passage, not by the language model."""
    best = df.sort_values("rerank_score", ascending=False).iloc[0]
    s = float(best["start"])
    return f"Watch: video {best['number']}, \"{best['title']}\", at {int(s // 60)}:{int(s % 60):02d}."


def ask_llm(prompt: str) -> str:
    r = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "keep_alive": LLM_KEEP_ALIVE,
            "options": {"num_predict": LLM_MAX_TOKENS},
        },
        timeout=LLM_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["response"]


def is_small_talk(text: str) -> bool:
    from agent import is_small_talk as check  # lazy: agent.py needs the ollama package

    return check(text)


def run_router(question: str, top_k: int):
    """Send one question through the LangGraph router, using the functions above."""
    found = {}

    def search(query):
        df = retrieve(query, top_k)
        found["df"] = df
        return {"in_course": is_covered(df), "chunks": df.to_dict(orient="records")}

    def chat(query, chunks):
        if not chunks:
            return ask_llm(SMALL_TALK_PROMPT + query).strip()
        df = found["df"]
        return ask_llm(build_prompt(query, df)).strip() + "\n\n" + watch_line(df)

    result = run_graph(build_graph(is_small_talk, search, chat), question)
    return result, found.get("df")


@app.get("/health")
def health():
    """Liveness: the web server is running."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness: the index files exist and Ollama has both models."""
    problems = [f"missing file: {name}" for name in (
        os.environ.get("EMBEDDINGS_FILE", "embeddings_merged.joblib"),
        os.environ.get("INDEX_FILE", "faiss_index_merged.bin")) if not os.path.exists(name)]
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        names = [m["name"] for m in r.json()["models"]]
        for model in (LLM_MODEL, EMBED_MODEL):
            wanted = model if ":" in model else model + ":latest"
            if wanted not in names:
                problems.append(f"model not pulled: {model}")
    except requests.RequestException:
        problems.append("Ollama is not reachable")
    if problems:
        raise HTTPException(status_code=503, detail=problems)
    return {"status": "ready"}


@app.post("/ask", response_model=Answer)
def ask(body: Question):
    start = time.time()
    result, df = run_router(body.question, body.top_k)
    route = result["route"]
    if route == "error":
        raise HTTPException(status_code=503, detail="Could not get an answer right now. Please try again.")
    answer = NOT_COVERED if route == "refuse" else result["answer"]
    sources = [
        Source(
            title=str(row["title"]),
            number=str(row["number"]),
            start=float(row["start"]),
            end=float(row["end"]),
            text=str(row["text"]),
        )
        for _, row in df.iterrows()
    ] if route == "answer" else []
    return Answer(answer=answer, sources=sources, latency_seconds=round(time.time() - start, 2), route=route)


@app.get("/")
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))
