"""LangGraph router for the teaching assistant.

small talk      -> short reply, no search
course question -> search lectures -> answer from the chunks
out of course   -> search lectures -> refuse
failure         -> retry once -> polite error message
"""
import json
import logging
import time
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

log = logging.getLogger("router")

REFUSAL = "Sorry, I can only answer questions related to the course."
ERROR_MESSAGE = "Sorry, something went wrong. Please try again in a moment."


class State(TypedDict, total=False):
    question: str
    chunks: list
    in_course: bool
    failed: bool
    answer: str
    route: str


# Real functions are imported inside, so tests can run without the models.
def real_is_small_talk(text):
    from agent import is_small_talk
    return is_small_talk(text)


def real_search(query):
    from tools import search_lectures
    return search_lectures(query)


def real_chat(question, chunks):
    import ollama
    from agent import MODEL, SYSTEM

    if chunks:
        context = json.dumps(chunks, default=str)
        question = f"Lecture chunks:\n{context}\n\nQuestion: {question}"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    return ollama.chat(model=MODEL, messages=messages)["message"]["content"]


def with_retry(func, *args, attempts=2, wait=1.0):
    """Call func, trying again if it fails. Raises the last error."""
    for attempt in range(1, attempts + 1):
        try:
            return func(*args)
        except Exception:
            log.warning("%s failed (attempt %d of %d)", func.__name__, attempt, attempts,
                        exc_info=True)
            if attempt == attempts:
                raise
            time.sleep(wait)


def build_graph(is_small_talk=real_is_small_talk, search=real_search, chat=real_chat,
                wait=1.0):
    def reply(question, chunks, route):
        try:
            return {"answer": with_retry(chat, question, chunks, wait=wait), "route": route}
        except Exception:
            return {"answer": ERROR_MESSAGE, "route": "error"}

    def small_talk(state):
        return reply(state["question"], [], "small_talk")

    def retrieve(state):
        try:
            result = with_retry(search, state["question"], wait=wait)
        except Exception:
            return {"failed": True}
        return {"in_course": result["in_course"], "chunks": result["chunks"]}

    def answer(state):
        return reply(state["question"], state["chunks"], "answer")

    def refuse(state):
        return {"answer": REFUSAL, "route": "refuse"}

    def error(state):
        return {"answer": ERROR_MESSAGE, "route": "error"}

    def first_step(state):
        return "small_talk" if is_small_talk(state["question"]) else "retrieve"

    def after_search(state):
        if state.get("failed"):
            return "error"
        return "answer" if state["in_course"] else "refuse"

    graph = StateGraph(State)
    graph.add_node("small_talk", small_talk)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_node("refuse", refuse)
    graph.add_node("error", error)

    graph.add_conditional_edges(START, first_step, ["small_talk", "retrieve"])
    graph.add_conditional_edges("retrieve", after_search, ["answer", "refuse", "error"])
    for node in ("small_talk", "answer", "refuse", "error"):
        graph.add_edge(node, END)
    return graph.compile()


def ask(app, question):
    """Run one question and log which route it took and how long it needed."""
    start = time.time()
    result = app.invoke({"question": question})
    log.info("route=%s seconds=%.1f", result["route"], time.time() - start)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    app = build_graph()
    while True:
        q = input("Ask a question (or type exit): ").strip()
        if q.lower() == "exit":
            break
        if q:
            result = ask(app, q)
            print(f"\n[route: {result['route']}]\n{result['answer']}\n")
