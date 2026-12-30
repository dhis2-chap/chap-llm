"""A small local server for live demos: explain an example input with a chosen model.

    uv run python scripts/demo_server.py
    CHAP_LLM_DEMO_14B_URL=https://<pod-id>-11434.proxy.runpod.net/v1 uv run python scripts/demo_server.py

Development only, not part of the library. It runs the real pipeline (facts -> prompt ->
LLM -> output check, through ``chap_llm.explain``) on the eval harness's inputs, which are
all on the approved example list, so no real data can be sent. It listens on 127.0.0.1 and
answers browser pages served from localhost only.

    GET  /health   -> {"writers": {name: configured?}, "inputs": {name: result_type}}
    POST /explain  {"input": "lao_large", "audience": "epidemiologist", "writer": "qwen2.5:3b"}
                   -> the ExplanationResponse as JSON, plus "writer" and "seconds"

Writers: qwen2.5:3b on the local Ollama server; qwen2.5:14b on the server in
CHAP_LLM_DEMO_14B_URL (for example a rented GPU pod running Ollama), when it is set.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for evals/, as the harness runs

from chap_llm.contracts.audience import AUDIENCES  # noqa: E402
from chap_llm.explain import explain  # noqa: E402
from chap_llm.llm.client import LLMClient, OpenAICompatibleClient  # noqa: E402
from chap_llm.llm.config import LLMConfig  # noqa: E402
from evals.inputs import INPUTS  # noqa: E402
from evals.result_types import facts_for  # noqa: E402

LOCAL_OLLAMA = "http://localhost:11434/v1"
POD_URL_VARIABLE = "CHAP_LLM_DEMO_14B_URL"
ALLOWED_ORIGIN_HOSTS = {"localhost", "127.0.0.1"}


def writer_urls(environ: dict[str, str]) -> dict[str, str | None]:
    """Each writer and the server it runs on (None: not configured)."""
    return {"qwen2.5:3b": LOCAL_OLLAMA, "qwen2.5:14b": environ.get(POD_URL_VARIABLE) or None}


def make_client(writer: str, url: str) -> LLMClient:
    """The same settings as the eval harness: temperature 0, room for the JSON, a long read timeout."""
    return OpenAICompatibleClient(LLMConfig(base_url=url, model=writer, temperature=0.0, read_timeout=300, max_tokens=1500))


def handle_explain(payload: Any, urls: dict[str, str | None], client_for: Callable[[str, str], LLMClient]) -> tuple[int, dict]:
    """(HTTP status, JSON body) for one /explain request. Never raises for a bad request."""
    if not isinstance(payload, dict):
        return 400, {"error": "Send a JSON object."}
    name, audience, writer = payload.get("input"), payload.get("audience"), payload.get("writer")
    if name not in INPUTS:
        return 400, {"error": f"Unknown input. Choose one of: {', '.join(INPUTS)}."}
    if audience not in AUDIENCES:
        return 400, {"error": f"Unknown audience. Choose one of: {', '.join(AUDIENCES)}."}
    if writer not in urls:
        return 400, {"error": f"Unknown writer. Choose one of: {', '.join(urls)}."}
    if urls[writer] is None:
        return 503, {"error": f"{writer} is not configured: set {POD_URL_VARIABLE} and restart the server."}

    item = INPUTS[name]
    facts = facts_for(item, audience)
    started = time.perf_counter()
    response = explain(facts, audience, client_for(writer, urls[writer]), result_type=item.result_type)
    return 200, response.model_dump(mode="json") | {"writer": writer, "seconds": round(time.perf_counter() - started, 1)}


def allowed_origin(origin: str | None) -> str | None:
    """The Origin header to echo back for CORS: only pages served from this machine."""
    if origin and urlparse(origin).hostname in ALLOWED_ORIGIN_HOSTS:
        return origin
    return None


class DemoHandler(BaseHTTPRequestHandler):
    urls: dict[str, str | None] = {}

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        origin = allowed_origin(self.headers.get("Origin"))
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:  # CORS preflight
        self.send_response(204)
        origin = allowed_origin(self.headers.get("Origin"))
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path != "/health":
            return self._send(404, {"error": "Not found."})
        self._send(200, {
            "writers": {writer: url is not None for writer, url in self.urls.items()},
            "inputs": {name: item.result_type for name, item in INPUTS.items()},
        })

    def do_POST(self) -> None:
        if self.path != "/explain":
            return self._send(404, {"error": "Not found."})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"null")
        except (ValueError, json.JSONDecodeError):
            return self._send(400, {"error": "Send a JSON object."})
        status, body = handle_explain(payload, self.urls, make_client)
        self._send(status, body)

    def log_message(self, format: str, *args: Any) -> None:  # one short line per request, no bodies
        logging.info("%s %s", self.command, self.path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    DemoHandler.urls = writer_urls(dict(os.environ))
    for writer, url in DemoHandler.urls.items():
        logging.info("%s -> %s", writer, url or f"not configured (set {POD_URL_VARIABLE})")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
    logging.info("Demo server on http://127.0.0.1:%d (Ctrl+C to stop)", args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
