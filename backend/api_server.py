"""Python REST API Server for Explainable AI (XAI) Fraud Detection.

Listens on 127.0.0.1:5001 (proxied from the Express web server on port 3000).
Uses Python's built-in http.server.ThreadingHTTPServer so no external pip
installation is required at runtime.
"""

from __future__ import annotations

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from fraud_engine import FraudLabEngine

HOST = "127.0.0.1"
PORT = int(os.environ.get("PYTHON_API_PORT", "5001"))
MAX_BODY_BYTES = 64 * 1024  # 64 KB limit

BOOT_START = time.perf_counter()
print("[python-api] Initializing synthetic dataset (40,000 records) and training models...", flush=True)
ENGINE = FraudLabEngine()
BOOT_MS = round((time.perf_counter() - BOOT_START) * 1000.0, 1)
print(
    f"[python-api] Ready in {BOOT_MS} ms | Selected model: {ENGINE.selected_model} "
    f"| Test frauds: {sum(ENGINE.y_test)}/{len(ENGINE.y_test)} | Listening on http://{HOST}:{PORT}",
    flush=True,
)


class FraudAPIHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Keep stdout clean; Express logs important errors
        pass

    def _send_json(self, status: int, payload: object) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Backend-Runtime", "Python 3.11")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> object:
        length_header = self.headers.get("Content-Length")
        if not length_header:
            return {}
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError("Request body exceeds maximum allowed size.")
        body = self.rfile.read(length)
        if not body:
            return {}
        try:
            return json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON request body.") from exc

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        def param(name: str, default: str | None = None) -> str | None:
            vals = qs.get(name)
            return vals[0] if vals else default

        try:
            if path == "/health":
                self._send_json(200, {
                    "ok": True,
                    "runtime": f"Python {sys.version.split()[0]}",
                    "bootMs": BOOT_MS,
                    "selectedModel": ENGINE.selected_model,
                    "datasetRows": len(ENGINE.X),
                })
                return

            if path == "/overview":
                self._send_json(200, ENGINE.get_overview())
                return

            if path == "/threshold":
                model_id = param("model")
                t_raw = param("t")
                t_val = float(t_raw) if t_raw is not None else None
                self._send_json(200, ENGINE.get_threshold_analysis(model_id=model_id, threshold=t_val))
                return

            if path == "/transactions":
                model_id = param("model")
                filter_mode = param("filter", "all") or "all"
                q = param("q", "") or ""
                limit_raw = param("limit", "60") or "60"
                limit = int(limit_raw)
                self._send_json(200, ENGINE.get_transactions(model_id=model_id, filter_mode=filter_mode, query=q, limit=limit))
                return

            if path == "/sample-cases":
                self._send_json(200, ENGINE.get_sample_cases())
                return

            if path == "/decisions":
                self._send_json(200, {"items": ENGINE.get_decisions()})
                return

            self._send_json(404, {"error": f"Endpoint not found: {path}"})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            print(f"[python-api] GET {path} error: {exc}", flush=True)
            self._send_json(500, {"error": "Internal Python engine error."})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json()

            if path == "/score":
                if not isinstance(body, dict):
                    raise ValueError("Body must be a JSON object.")
                features = body.get("features")
                model_id = body.get("modelId")
                if features is None:
                    # Allow flat object with feature keys directly
                    features = {k: v for k, v in body.items() if k != "modelId"}
                result = ENGINE.score_transaction(features, model_id=model_id)
                self._send_json(200, result)
                return

            if path == "/run-tests":
                self._send_json(200, ENGINE.run_test_suite())
                return

            if path == "/decisions":
                entry = ENGINE.record_decision(body)
                self._send_json(201, entry)
                return

            self._send_json(404, {"error": f"Endpoint not found: {path}"})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc), "exceptionType": "ValueError"})
        except Exception as exc:
            print(f"[python-api] POST {path} error: {exc}", flush=True)
            self._send_json(500, {"error": "Internal Python engine error."})


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), FraudAPIHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
