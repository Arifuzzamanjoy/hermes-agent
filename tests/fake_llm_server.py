"""A local OpenAI-compatible chat server for offline end-to-end runs.

Each test passes a ``responder(messages, model) -> str`` that decides the
reply from the prompt, so a whole pipeline (LiteLLM, DSPy, TextGrad, the
judge) runs for real against scripted models without network access or
API keys. Every request is recorded on ``server.requests``.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

Responder = Callable[[list[dict], str], str]


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep test output clean
        pass

    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": "fake", "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        responses_api = self.path.rstrip("/").endswith("/responses")
        if responses_api:
            messages = _responses_input(payload)
        else:
            messages = [{"role": m.get("role"), "content": _text(m.get("content"))}
                        for m in payload.get("messages", [])]
        model = payload.get("model", "")
        server = self.server
        with server.lock:
            server.requests.append({"model": model, "messages": messages, "path": self.path, "raw": payload})
        try:
            reply = server.responder(messages, model)
        except Exception as e:  # surface responder bugs as a 500 the client reports
            reply, status = f"responder error: {e}", 500
        else:
            status = 200
        prompt_tokens = sum(len(m["content"].split()) for m in messages)
        completion_tokens = len(reply.split())
        if responses_api:
            body = json.dumps({
                "id": f"resp-{len(server.requests)}",
                "object": "response",
                "created_at": int(time.time()),
                "status": "completed",
                "model": model,
                "output": [{"type": "message", "id": f"msg-{len(server.requests)}", "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": reply, "annotations": []}]}],
                "usage": {"input_tokens": prompt_tokens, "output_tokens": completion_tokens,
                          "total_tokens": prompt_tokens + completion_tokens},
            }).encode()
            self._send(status, body)
            return
        body = json.dumps({
            "id": f"chatcmpl-{len(server.requests)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
        }).encode()
        self._send(status, body)

    def _send(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _responses_input(payload: dict) -> list[dict]:
    """OpenAI Responses API ``instructions`` + ``input`` as chat-style messages."""
    messages = []
    if payload.get("instructions"):
        messages.append({"role": "system", "content": payload["instructions"]})
    items = payload.get("input", [])
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    for item in items:
        content = item.get("content", "")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        messages.append({"role": item.get("role", "user"), "content": content})
    return messages


@contextmanager
def fake_llm_server(responder: Responder, monkeypatch=None):
    """Serve ``responder`` on 127.0.0.1 and point OpenAI-style clients at it."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.responder = responder
    server.requests = []
    server.lock = threading.Lock()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    if monkeypatch is not None:
        monkeypatch.setenv("OPENAI_API_BASE", base)
        monkeypatch.setenv("OPENAI_BASE_URL", base)
        monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    try:
        server.base_url = base
        yield server
    finally:
        server.shutdown()
        server.server_close()


def system_of(messages: list[dict]) -> str:
    return next((m["content"] for m in messages if m["role"] in ("system", "developer")), "")


def last_user(messages: list[dict]) -> str:
    return next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
