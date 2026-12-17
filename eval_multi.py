"""Multi-agent orchestration eval for /agent/multi.
Tests ROUTING, DECOMPOSITION, TERMINATION — not answer prose.
Start the API first (uvicorn main:app), then:  python -I eval_multi.py
"""
import json
import requests
import os
import sys
from dotenv import load_dotenv

load_dotenv()  # picks up the same API_KEY the server uses

BASE = "http://127.0.0.1:8000"
ENDPOINT = sys.argv[1] if len(sys.argv) > 1 else "/agent/graph/stream"
API_KEY = os.environ.get("API_KEY", "")


def run_multi(q):
    specialists, answer, outcome, event = [], None, None, None
    started_ids, orphans = set(), []
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    with requests.get(f"{BASE}{ENDPOINT}", params={"q": q}, headers=headers, stream=True) as r:
        if r.status_code != 200:
            print(f"  !! HTTP {r.status_code}: {r.text[:200]}")
            return {"specialists": [], "answer": "", "outcome": None, "orphans": []}
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = json.loads(line.split(":", 1)[1].strip())
                if event == "step":
                    sid, status = data.get("id"), data.get("status")
                    if status == "started":
                        started_ids.add(sid)
                        if data.get("agent") in ("retriever", "analyst"):
                            specialists.append(data["agent"])
                    elif status in ("completed", "failed") and sid not in started_ids:
                        # completed/failed that never started = the dup signature
                        orphans.append(sid)
                elif event == "answer":
                    answer, outcome = data.get(
                        "answer", ""), data.get("outcome")
                elif event == "error":
                    outcome = "error"
    return {"specialists": specialists, "answer": answer or "",
            "outcome": outcome, "orphans": orphans}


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


 # all fixture/real repos have 0 stars, so ranking by stars is degenerate; language_breakdown is the only non-degenerate dimension the tools expose, and it forces retriever (find top language + a repo in it) → analyst (analyse it).
CASES = [
    {"name": "routing: simple fact -> retriever only",
     "q": "how many repositories do I have?", "check": check_routing},
    {"name": "decomposition: analysis -> retriever then analyst",
     "q": "which programming language do I use most, and give me a detailed analysis of one of my repositories in that language?",
     "check": check_decomposition},
    {"name": "termination: unanswerable -> ends cleanly",
     "q": "how many seven starred repositories would I have in two days?",
     "check": check_termination},
]

passed = 0
for c in CASES:
    r = run_multi(c["q"])
    ok = c["check"](r) and not r["orphans"]
    print(f"[{'PASS' if ok else 'FAIL'}] {c['name']}")
    print(f"        specialists={r['specialists']}  outcome={r['outcome']}")
    if r["orphans"]:
        print(
            f"        !! orphan steps (completed/failed, never started): {r['orphans']}")
    print(f"        answer={r['answer'][:110]}\n")
    passed += ok

print(f"=== {passed}/{len(CASES)} orchestration checks passed ===")
raise SystemExit(0 if passed == len(CASES) else 1)
