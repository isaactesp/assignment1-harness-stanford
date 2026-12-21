"""A local web interface to watch the harness work with an Ollama model.

    uv run python dev/app.py            # then open http://localhost:8765

Development only (outside the graded package). Every pipeline runs through
the same adapters the tests call, with an OllamaLM in place of the course
model. Each run is a background job; the page polls it and shows every step
as it happens: each model call (the exact messages sent and the reply), each
search, the parsed tool call and the tool result.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from ollama_lm import DEFAULT_MODEL, OllamaLM, ollama_status  # noqa: E402

from cs329z_hw1 import adapters, data  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures"
RESULT_CHARS = 4000  # how much of a tool result the page shows

# ---------------------------------------------------------------- archive ---

_archive_lock = threading.Lock()
_archive: dict = {}


def archive() -> dict:
    """The emails, an id lookup and the BM25 index, built once on first use."""
    with _archive_lock:
        if not _archive:
            emails = data.load_emails()
            docs = [data.email_text(e) for e in emails]
            _archive.update(
                emails=emails,
                by_id={e["id"]: e for e in emails},
                index=adapters.run_bm25_build(docs),
            )
        return _archive


def bm25_emails(query: str, k: int) -> list[tuple[dict, float]]:
    a = archive()
    return [(a["emails"][doc_id], score) for doc_id, score in adapters.run_bm25_search(a["index"], query, k)]


def email_summary(email: dict, score: float | None = None) -> dict:
    body = " ".join((email.get("body") or "").split())
    out = {
        "id": email["id"],
        "from": email.get("from") or "",
        "to": email.get("to") or [],
        "date": email.get("date") or "",
        "subject": email.get("subject") or "",
        "snippet": body[:220],
    }
    if score is not None:
        out["score"] = round(score, 3)
    return out


def _fixture(name: str):
    path = FIXTURES / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def examples() -> dict:
    priority = _fixture("priority_gold.json")
    picked = []
    for label in ("urgent", "normal", "ignore"):
        picked += [item for item in priority if item["category"] == label][:5]
    return {
        "priority": [
            {"id": it["email"]["id"], "subject": it["email"]["subject"], "gold": it["category"]}
            for it in picked
        ],
        "digest": [
            {
                "date": d["date"],
                "n": len(d["email_ids"]),
                "urgent": [g[0] for it in d["urgent"] for g in it["must_mention"]],
                "ignore": [t for it in d["ignore"] for t in it["must_not_mention"]],
            }
            for d in _fixture("digest_days.json")
        ],
        "qa": [
            {"question": q["question"], "answers": q["answers"][:3], "hops": q["hops"], "support": q["support"]}
            for q in _fixture("email_qa.json")
        ],
    }


# ------------------------------------------------------------------- jobs ---

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_job_ids = itertools.count(1)


class Job:
    def __init__(self, pipeline: str, params: dict):
        self.id = str(next(_job_ids))
        self.record = {
            "id": self.id, "pipeline": pipeline, "params": params, "status": "running",
            "events": [], "result": None, "error": None, "started": time.time(),
        }
        with _jobs_lock:
            _jobs[self.id] = self.record

    def emit(self, event: dict) -> None:
        event = dict(event, t=round(time.time() - self.record["started"], 1))
        with _jobs_lock:
            self.record["events"].append(event)

    def log(self, text: str) -> None:
        self.emit({"kind": "log", "text": text})

    def lm(self, model: str) -> OllamaLM:
        return OllamaLM(model, on_event=self.emit)


def run_priority(job: Job, p: dict) -> dict:
    email = archive()["by_id"].get(p.get("email_id", "").strip())
    if email is None:
        raise ValueError(f"No email with id {p.get('email_id')!r}.")
    gold = {it["email"]["id"]: it["category"] for it in _fixture("priority_gold.json")}
    job.log("One model call: the rubric as the system prompt, the email as the user message.")
    result = adapters.run_priority(email, job.lm(p["model"]))
    return {"email": dict(email_summary(email), body=email.get("body") or ""),
            "result": result, "gold": gold.get(email["id"])}


def run_digest(job: Job, p: dict) -> dict:
    date = p.get("date", "").strip()
    limit = max(1, int(p.get("limit") or 8))
    fixture = {d["date"]: d for d in _fixture("digest_days.json")}
    archive()
    if date in fixture:
        by_id = archive()["by_id"]
        emails = [by_id[i] for i in fixture[date]["email_ids"]][:limit]
        job.log(f"Test day: using the first {len(emails)} of the {len(fixture[date]['email_ids'])} emails the live test uses.")
    else:
        emails = data.emails_on(date)[:limit]
        job.log(f"Using the first {len(emails)} emails of {date}.")
    job.log(f"{len(emails)} priority calls (concurrent; Ollama queues them), then one call that writes the digest.")
    digest = adapters.run_daily_digest(emails, job.lm(p["model"]))
    return {"digest": digest, "words": len(digest.split()),
            "emails": [email_summary(e) for e in emails]}


def run_bm25(job: Job, p: dict) -> dict:
    query, k = p.get("query", ""), int(p.get("k") or 10)
    job.log("No model involved: tokenize the query, walk the postings of its terms, rank by BM25.")
    start = time.perf_counter()
    hits = bm25_emails(query, k)
    ms = (time.perf_counter() - start) * 1000
    return {"hits": [email_summary(e, s) for e, s in hits], "ms": round(ms, 2)}


def run_qa(job: Job, p: dict) -> dict:
    from cs329z_hw1.pipelines.email_qa import answer_question

    question = p.get("question", "").strip()
    k, body_chars = int(p.get("k") or 4), int(p.get("body_chars") or 800)
    archive()

    def search(query: str, k: int = 5) -> list[dict]:
        hits = bm25_emails(query, k)
        job.emit({"kind": "search", "query": query, "k": k,
                  "results": [email_summary(e, s) for e, s in hits]})
        return [e for e, _ in hits]

    job.log(f"Loop owned by code: at most 3 searches of {k} emails, bodies cut to {body_chars} characters.")
    result = answer_question(question, search, job.lm(p["model"]), k=k, body_chars=body_chars)
    gold = next((q for q in _fixture("email_qa.json") if q["question"] == question), None)
    return {"result": result, "gold": gold and {"answers": gold["answers"], "support": gold["support"]}}


def run_protocol(job: Job, p: dict) -> dict:
    from cs329z_hw1.cardinal import cardinal_spec

    def search_emails(query: str, k: int = 5) -> str:
        hits = bm25_emails(query, min(int(k), 10))
        if not hits:
            return "No emails match."
        return "\n".join(f"{e['id']} | {e['date'][:10]} | {e.get('from')} | {e.get('subject') or '(no subject)'}"
                         for e, _ in hits)

    def read_email(email_id: str) -> str:
        email = archive()["by_id"].get(email_id)
        if email is None:
            raise LookupError(f"No email with id {email_id!r}.")
        body = email.get("body") or ""
        return (f"From: {email.get('from')}\nTo: {', '.join(email.get('to') or [])}\nDate: {email.get('date')}\n"
                f"Subject: {email.get('subject')}\n\n{body[:3000]}")

    registry = adapters.run_tool_registry([
        cardinal_spec("search_emails", "Search the 2001 email archive by keywords (BM25). "
                      "Returns one line per email: id, date, sender, subject.", search_emails),
        cardinal_spec("read_email", "Read one email of the archive by its id (em-NNNNN).", read_email),
    ])
    system = "You are an assistant with tools.\n\n" + adapters.run_render_tools(registry.schemas())
    archive()
    job.log("One step of the agent loop: render the tools, one model call, parse the reply, execute the call.")
    reply = job.lm(p["model"])([{"role": "system", "content": system},
                                {"role": "user", "content": p.get("request", "")}])
    parsed = adapters.run_parse_response(reply)
    call = parsed.tool_call
    job.emit({"kind": "parse", "text": parsed.text, "error": parsed.error,
              "tool_call": call and {"name": call.name, "args": call.args}})
    out = {"parsed": {"text": parsed.text, "error": parsed.error,
                      "tool_call": call and {"name": call.name, "args": call.args}}}
    if call is not None:
        result = registry.execute(call.name, call.args)
        job.emit({"kind": "tool_result", "name": call.name, "status": result.status,
                  "content": result.content[:RESULT_CHARS]})
        out["tool_result"] = {"status": result.status, "content": result.content[:RESULT_CHARS]}
        job.log("The agent loop (Problem 7, not built yet) would now send this result back to the model "
                "and call it again, until it answers without a tool call.")
    return out


PIPELINES = {"priority": run_priority, "digest": run_digest, "bm25": run_bm25,
             "qa": run_qa, "protocol": run_protocol}


def start_job(pipeline: str, params: dict) -> str:
    if pipeline not in PIPELINES:
        raise ValueError(f"Unknown pipeline {pipeline!r}.")
    params = dict(params, model=params.get("model") or DEFAULT_MODEL)
    job = Job(pipeline, params)

    def work():
        try:
            result = PIPELINES[pipeline](job, params)
            status = "done"
        except Exception as exc:  # shown on the page
            result, status = None, "error"
            job.record["error"] = f"{type(exc).__name__}: {exc}"
            job.emit({"kind": "log", "text": traceback.format_exc(limit=3)})
        with _jobs_lock:
            job.record.update(result=result, status=status,
                              seconds=round(time.time() - job.record["started"], 1))

    threading.Thread(target=work, daemon=True).start()
    return job.id


# ------------------------------------------------------------------- http ---


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def _send(self, code: int, payload, content_type="application/json") -> None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                self._send(200, (HERE / "static" / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/status":
                self._send(200, dict(ollama_status(), default_model=DEFAULT_MODEL,
                                     archive_loaded=bool(_archive)))
            elif url.path == "/api/examples":
                self._send(200, examples())
            elif url.path == "/api/job":
                since = int(q.get("since", 0))
                with _jobs_lock:
                    rec = _jobs.get(q.get("id", ""))
                    if rec is None:
                        return self._send(404, {"error": "no such job"})
                    snapshot = dict(rec, events=rec["events"][since:], total_events=len(rec["events"]))
                self._send(200, snapshot)
            else:
                self._send(404, {"error": "not found"})
        except Exception as exc:
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if urlparse(self.path).path == "/api/run":
                self._send(200, {"job": start_job(body.get("pipeline", ""), body.get("params") or {})})
            else:
                self._send(404, {"error": "not found"})
        except Exception as exc:
            self._send(400, {"error": f"{type(exc).__name__}: {exc}"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    status = ollama_status()
    print(f"Ollama at {status['url']}: {'ok, models ' + ', '.join(status['models']) if status['ok'] else 'NOT reachable'}")
    threading.Thread(target=archive, daemon=True).start()  # load emails and build BM25 in the background
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Open http://localhost:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
