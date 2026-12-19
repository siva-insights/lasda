"""The LASDA Helper chat: it finds the right parts of LASDA's documentation and code, and answers from them."""
from lasda_core import assistant
from lasda_core.jobs import Job
from lasda_core.llm import LLMConfig


def _labels(q):
    return " | ".join(c["label"] for c in assistant.search(q))


def test_index_covers_docs_page_and_code():
    files = {c["label"].split(":")[0].split(" (")[0] for c in assistant.index()["chunks"]}
    for f in ("README.md", "HOW_IT_WORKS.md", "index.html", "helper.html", "app.py", "engine.py", "dashboard.py"):
        assert f in files, f


def test_search_finds_the_relevant_part():
    assert "Interactive dashboard" in _labels("how do I build a dashboard and share it")
    assert "robustness" in _labels("which robustness checks are run").lower()
    assert "template" in _labels("can I use my own report template").lower()
    assert "Common problems" in _labels("Draft the preparation plan says not found")


def test_answer_uses_excerpts_page_state_and_history(monkeypatch):
    seen = {}

    def fake_chat(cfg, system, user, **kw):
        seen["system"], seen["user"] = system, user
        return "  Open Step 6 and click Build the dashboard.  "

    monkeypatch.setattr(assistant, "chat", fake_chat)
    job = Job("chat")
    r = assistant.answer(job, LLMConfig.from_dict({"provider": "ollama", "model": "x"}), "How do I make a dashboard?",
                         history=[{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}],
                         page_state="Step 6 Interactive dashboard: open")
    assert r["answer"] == "Open Step 6 and click Build the dashboard."
    assert r["sources"] and "index.html" in r["sources"]
    assert "Step 6 Interactive dashboard: open" in seen["user"] and "User: hello" in seen["user"]
    assert "ONLY the excerpts" in seen["system"]
    assert [s["status"] for s in job.steps] == ["done", "done"]


def test_empty_question_is_refused():
    import pytest
    with pytest.raises(RuntimeError):
        assistant.answer(Job("chat"), LLMConfig.from_dict({"provider": "ollama", "model": "x"}), "   ")


def test_ask_endpoint(monkeypatch):
    import time
    from fastapi.testclient import TestClient
    import app as helper_app
    monkeypatch.setattr(assistant, "chat", lambda cfg, system, user, **kw: "Use Step 2.")
    c = TestClient(helper_app.app)
    assert c.get("/health").json()["api"] >= 32
    assert c.post("/assistant/ask", json={"llm": {"provider": "ollama", "model": "x"}, "question": " "}).status_code == 400
    jid = c.post("/assistant/ask", json={"llm": {"provider": "ollama", "model": "x"}, "question": "Where do I load data?",
                                         "history": [], "page_state": ""}).json()["job_id"]
    for _ in range(50):
        d = c.get(f"/jobs/{jid}").json()
        if d["status"] != "running":
            break
        time.sleep(0.05)
    assert d["status"] == "done" and d["result"]["answer"] == "Use Step 2."
