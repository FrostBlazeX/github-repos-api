"""Multi-agent orchestration eval for /agent/multi.
Tests ROUTING, DECOMPOSITION, TERMINATION — not answer prose.
Start the API first (uvicorn main:app), then:  python -I eval_multi.py
"""
import json
import requests
import sys

BASE = "http://127.0.0.1:8000"
ENDPOINT = sys.argv[1] if len(sys.argv) > 1 else "/agent/multi"


def run_multi(q):
    """Call /agent/multi, parse the SSE stream.
    Returns {specialists (ordered as dispatched), answer, outcome}."""
    specialists, answer, outcome, event = [], None, None, None
    with requests.get(f"{BASE}{ENDPOINT}", params={"q": q}, stream=True) as r:
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = json.loads(line.split(":", 1)[1].strip())
                if (event == "step" and data.get("status") == "started"
                        and data.get("id") in ("retriever", "analyst")):
                    specialists.append(data["id"])
                elif event == "answer":
                    answer, outcome = data.get(
                        "answer", ""), data.get("outcome")
                elif event == "error":
                    outcome = "error"
    return {"specialists": specialists, "answer": answer or "", "outcome": outcome}


def check_routing(r):          # simple fact -> retriever only, never analyst
    return ("analyst" not in r["specialists"]
            and "18" in r["answer"] and r["outcome"] == "answered")


def check_decomposition(r):    # analysis -> both, retriever BEFORE analyst
    s = r["specialists"]
    return ("retriever" in s and "analyst" in s
            and s.index("retriever") < s.index("analyst")
            and r["outcome"] == "answered")


def check_termination(r):      # unanswerable -> ENDS cleanly, never errors/hangs
    return r["outcome"] in ("answered", "degraded")


CASES = [
    {"name": "routing: simple fact -> retriever only",
     "q": "how many repositories do I have?", "check": check_routing},
    {"name": "decomposition: analysis -> retriever then analyst",
     "q": "analyse my most popular repository", "check": check_decomposition},
    {"name": "termination: unanswerable -> ends cleanly",
     "q": "how many seven starred repositories would I have in two days?",
     "check": check_termination},
]

passed = 0
for c in CASES:
    r = run_multi(c["q"])
    ok = c["check"](r)
    print(f"[{'PASS' if ok else 'FAIL'}] {c['name']}")
    print(f"        specialists={r['specialists']}  outcome={r['outcome']}")
    print(f"        answer={r['answer'][:110]}\n")
    passed += ok

print(f"=== {passed}/{len(CASES)} orchestration checks passed ===")
raise SystemExit(0 if passed == len(CASES) else 1)
