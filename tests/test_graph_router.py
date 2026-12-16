from graph_router import build_graph


def make_app(small=False, in_course=True, calls=None):
    calls = [] if calls is None else calls

    def is_small_talk(text):
        return small

    def search(query):
        calls.append("search")
        chunks = [{"text": "selectors"}] if in_course else []
        return {"in_course": in_course, "chunks": chunks}

    def chat(question, chunks):
        calls.append("chat")
        return "fake answer"

    return build_graph(is_small_talk, search, chat)


def test_small_talk_skips_search():
    calls = []
    result = make_app(small=True, calls=calls).invoke({"question": "hi"})
    assert result["route"] == "small_talk"
    assert calls == ["chat"]


def test_course_question_searches_then_answers():
    calls = []
    result = make_app(calls=calls).invoke({"question": "What is a CSS selector?"})
    assert result["route"] == "answer"
    assert calls == ["search", "chat"]


def test_out_of_course_refuses_without_calling_llm():
    calls = []
    result = make_app(in_course=False, calls=calls).invoke({"question": "Who won the match?"})
    assert result["route"] == "refuse"
    assert calls == ["search"]
