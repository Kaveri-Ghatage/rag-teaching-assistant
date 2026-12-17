from graph_router import build_graph


def make_app(small=False, in_course=True, calls=None, search_fails=0, chat_fails=0):
    """Fake app. search_fails / chat_fails = how many first calls raise an error."""
    calls = [] if calls is None else calls

    def is_small_talk(text):
        return small

    def search(query):
        calls.append("search")
        if calls.count("search") <= search_fails:
            raise RuntimeError("search is down")
        chunks = [{"text": "selectors"}] if in_course else []
        return {"in_course": in_course, "chunks": chunks}

    def chat(question, chunks):
        calls.append("chat")
        if calls.count("chat") <= chat_fails:
            raise RuntimeError("model is down")
        return "fake answer"

    return build_graph(is_small_talk, search, chat, wait=0)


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


def test_search_is_retried_once():
    calls = []
    result = make_app(calls=calls, search_fails=1).invoke({"question": "selector?"})
    assert result["route"] == "answer"
    assert calls == ["search", "search", "chat"]


def test_search_failure_gives_polite_error():
    calls = []
    result = make_app(calls=calls, search_fails=2).invoke({"question": "selector?"})
    assert result["route"] == "error"
    assert "something went wrong" in result["answer"]
    assert "chat" not in calls


def test_model_failure_gives_polite_error():
    result = make_app(chat_fails=2).invoke({"question": "selector?"})
    assert result["route"] == "error"
