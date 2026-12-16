"""LangGraph router for the teaching assistant.

small talk      -> short reply, no search
course question -> search lectures -> answer from the chunks
out of course   -> search lectures -> refuse
"""
import json
from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class State(TypedDict, total=False):
    question: str
    chunks: list
    in_course: bool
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


def build_graph(is_small_talk=real_is_small_talk, search=real_search, chat=real_chat):
    def small_talk(state):
        return {"answer": chat(state["question"], []), "route": "small_talk"}

    def retrieve(state):
        result = search(state["question"])
        return {"in_course": result["in_course"], "chunks": result["chunks"]}

    def answer(state):
        return {"answer": chat(state["question"], state["chunks"]), "route": "answer"}

    def refuse(state):
        return {"answer": "Sorry, I can only answer questions related to the course.",
                "route": "refuse"}

    def first_step(state):
        return "small_talk" if is_small_talk(state["question"]) else "retrieve"

    def after_search(state):
        return "answer" if state["in_course"] else "refuse"

    graph = StateGraph(State)
    graph.add_node("small_talk", small_talk)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_node("refuse", refuse)

    graph.add_conditional_edges(START, first_step, ["small_talk", "retrieve"])
    graph.add_conditional_edges("retrieve", after_search, ["answer", "refuse"])
    graph.add_edge("small_talk", END)
    graph.add_edge("answer", END)
    graph.add_edge("refuse", END)
    return graph.compile()


if __name__ == "__main__":
    app = build_graph()
    while True:
        q = input("Ask a question (or type exit): ").strip()
        if q.lower() == "exit":
            break
        if q:
            result = app.invoke({"question": q})
            print(f"\n[route: {result['route']}]\n{result['answer']}\n")
