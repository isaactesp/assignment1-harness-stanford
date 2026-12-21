"""A local stand-in for cs329z_hw1.llm.LM that calls an Ollama model.

Development only: it is outside the graded package, and grading always uses
the course model. Same shape as LM: a list of {"role", "content"} messages
in, the reply text out, so it can be passed as ``lm`` to any pipeline.

    lm = OllamaLM("llama3.1")
    lm([{"role": "user", "content": "Say hello."}])

Replies are cached on disk under .lm_cache/ollama/ (gitignored), keyed on
the model, the context size and the exact messages, so a repeat is instant.
``on_event`` receives one dict when a call starts and one when it ends;
the web interface uses it to show each call live.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / ".lm_cache" / "ollama"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1")
DEFAULT_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))

_ids = itertools.count(1)


class OllamaLM:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        num_ctx: int = DEFAULT_NUM_CTX,
        on_event: Optional[Callable[[dict], None]] = None,
        cache: bool = True,
        timeout: float = 900.0,
    ) -> None:
        self.model = model
        self.num_ctx = num_ctx
        self.on_event = on_event
        self.cache = cache
        self.timeout = timeout
        self.calls = 0
        self.cached_calls = 0
        self.seconds = 0.0
        self._lock = threading.Lock()

    def __call__(self, messages: list[dict]) -> str:
        messages = [{"role": m["role"], "content": m["content"]} for m in messages]
        call_id = next(_ids)
        self._emit({"kind": "lm_start", "call": call_id, "messages": messages})
        start = time.time()
        key = hashlib.sha256(
            json.dumps([self.model, self.num_ctx, messages], sort_keys=True).encode()
        ).hexdigest()
        path = CACHE_DIR / f"{key}.json"
        cached = self.cache and path.exists()
        try:
            if cached:
                text = json.loads(path.read_text(encoding="utf-8"))["text"]
            else:
                text = self._complete(messages)
                if self.cache:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({"text": text}), encoding="utf-8")
        except Exception as exc:
            self._emit({"kind": "lm_end", "call": call_id, "error": f"{type(exc).__name__}: {exc}",
                        "seconds": round(time.time() - start, 1)})
            raise
        elapsed = time.time() - start
        with self._lock:
            self.calls += 1
            self.cached_calls += int(cached)
            self.seconds += elapsed
        self._emit({"kind": "lm_end", "call": call_id, "reply": text, "cached": cached,
                    "seconds": round(elapsed, 1)})
        return text

    def _complete(self, messages: list[dict]) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"num_ctx": self.num_ctx, "temperature": 0},
        }).encode()
        request = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read())
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama is not reachable at {OLLAMA_URL}: {exc}") from exc
        return (data.get("message") or {}).get("content") or ""

    def _emit(self, event: dict) -> None:
        if self.on_event is not None:
            self.on_event(event)


def ollama_status() -> dict:
    """Whether Ollama answers, and which models it has."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as response:
            models = [m["name"] for m in json.loads(response.read()).get("models", [])]
        return {"ok": True, "url": OLLAMA_URL, "models": models}
    except Exception as exc:
        return {"ok": False, "url": OLLAMA_URL, "error": str(exc), "models": []}
