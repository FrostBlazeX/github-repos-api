from types import SimpleNamespace
from fastapi.testclient import TestClient
import main
import pytest


@pytest.fixture(autouse=True)
def _agent_env(monkeypatch):
    main._AGENT_CACHE.clear()
    monkeypatch.setattr(main, "API_KEY", None)
    monkeypatch.setattr(main, "check_injection", lambda q: {"violation": 0})


def _completion(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls))])


class _FakeCompletions:
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def create(self, **_):
        self.calls += 1
        content, tools = self.script.pop(0) if self.script else (None, None)
        return _completion(content, tools)


class FakeClient:
    def __init__(self, script):
        self.chat = SimpleNamespace(completions=_FakeCompletions(script))


api = TestClient(main.app)


def test_planned_answer_comes_back(monkeypatch):
    monkeypatch.setattr(main, "make_plan", lambda q,
                        h: ["look it up", "answer"])
    # final answer on call 1
    fake = FakeClient([("Python, 5 repos.", None)])
    monkeypatch.setattr(main, "client", fake)

    body = api.get(
        "/agent", params={"q": "top language?", "plan": True}).json()

    assert body["answer"] == "Python, 5 repos."
    assert body["plan"] == ["look it up", "answer"]
    assert fake.chat.completions.calls == 1


def test_cap_stops_the_loop(monkeypatch):
    tool = SimpleNamespace(id="c1",
                           # unknown => no DB
                           function=SimpleNamespace(name="nonexistent_tool", arguments="{}"))
    # always asks for a tool
    fake = FakeClient([(None, [tool])] * 10)
    monkeypatch.setattr(main, "client", fake)

    body = api.get("/agent", params={"q": "loop please"}).json()

    assert body["answer"] == "Stopped after too many tool calls."
    assert fake.chat.completions.calls == 5


def test_model_error_degrades_gracefully(monkeypatch):

    class BoomCompletions:
        def create(self, **_):
            raise RuntimeError("groq exploded")

    monkeypatch.setattr(main, "client",
                        SimpleNamespace(chat=SimpleNamespace(completions=BoomCompletions())))

    body = api.get("/agent", params={"q": "anything"}).json()

    assert body["degraded"] is True
    assert "having trouble" in body["answer"]
