"""Vercel Python Serverless Function adapter for XAI Fraud Lab.

Reuses the exact same pure-Python FraudLabEngine from backend/fraud_engine.py
so both offline VS Code execution (via server.ts + backend/api_server.py) and
Vercel serverless deployment share identical ML training, threshold tuning,
exact 256-subset Shapley explanations, and live test verification.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fraud_engine import FraudLabEngine  # noqa: E402

MAX_BODY_BYTES = 64 * 1024  # 64 KB limit

_ENGINE: FraudLabEngine | None = None
_BOOT_MS: float = 0.0


def _get_engine() -> tuple[FraudLabEngine, float]:
    """Lazily initialize and cache the ML engine across warm serverless invocations."""
    global _ENGINE, _BOOT_MS
    if _ENGINE is None:
        started = time.perf_counter()
        # Vercel's deployment filesystem (/var/task) is read-only; use /tmp for decisions
        decisions_path = (
            os.path.join(tempfile.gettempdir(), "analyst_decisions.json")
            if os.environ.get("VERCEL")
            else str(BACKEND_DIR / "analyst_decisions.json")
        )
        _ENGINE = FraudLabEngine(decisions_path=decisions_path)
        _BOOT_MS = round((time.perf_counter() - started) * 1000.0, 1)
    return _ENGINE, _BOOT_MS


def _normalize_api_path(raw_path: str) -> str:
    """Normalize incoming Vercel path to the underlying route name."""
    path = raw_path or "/"
    if path.startswith("/api/index.py"):
        path = path[len("/api/index.py"):]
    elif path.startswith("/api"):
        path = path[len("/api"):]
    if not path.startswith("/"):
        path = "/" + path
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return path


class handler(BaseHTTPRequestHandler):  # noqa: N801 - Vercel requires lowercase 'handler'
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _send_json(self, status: int, payload: object) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Backend-Runtime", f"Python {sys.version.split()[0]} (Vercel)")
        self.send_header("Cache-Control", "no-store")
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
        path = _normalize_api_path(parsed.path)
        qs = parse_qs(parsed.query)

        def param(name: str, default: str | None = None) -> str | None:
            vals = qs.get(name)
            return vals[0] if vals else default

        try:
            if path == "/sklearn-reference":
                ref_path = BACKEND_DIR / "report_sklearn_reference.py"
                req_path = BACKEND_DIR / "requirements.txt"
                code = ref_path.read_text(encoding="utf-8") if ref_path.exists() else ""
                requirements = req_path.read_text(encoding="utf-8") if req_path.exists() else ""
                self._send_json(200, {"code": code, "requirements": requirements})
                return

            engine, boot_ms = _get_engine()

            if path == "/health":
                self._send_json(200, {
                    "ok": True,
                    "runtime": f"Python {sys.version.split()[0]}",
                    "bootMs": boot_ms,
                    "selectedModel": engine.selected_model,
                    "datasetRows": len(engine.X),
                })
                return

            if path == "/runtime-info":
                self._send_json(200, {
                    "webGateway": {
                        "runtime": "Vercel Serverless",
                        "framework": "Vercel Python Runtime",
                        "port": 443,
                    },
                    "mlBackend": {
                        "ready": True,
                        "port": 443,
                        "error": None,
                        "health": {
                            "ok": True,
                            "runtime": f"Python {sys.version.split()[0]}",
                            "bootMs": boot_ms,
                            "selectedModel": engine.selected_model,
                            "datasetRows": len(engine.X),
                        },
                    },
                    "reportPdfUrl": "/assets/aistudio/XAI_Fraud_Detection_Report_v3_87fd98ab.pdf",
                })
                return

            if path == "/overview":
                self._send_json(200, engine.get_overview())
                return

            if path == "/threshold":
                model_id = param("model")
                t_raw = param("t")
                t_val = float(t_raw) if t_raw is not None else None
                self._send_json(200, engine.get_threshold_analysis(model_id=model_id, threshold=t_val))
                return

            if path == "/transactions":
                model_id = param("model")
                filter_mode = param("filter", "all") or "all"
                q = param("q", "") or ""
                limit_raw = param("limit", "60") or "60"
                limit = int(limit_raw)
                self._send_json(
                    200,
                    engine.get_transactions(model_id=model_id, filter_mode=filter_mode, query=q, limit=limit),
                )
                return

            if path == "/sample-cases":
                self._send_json(200, engine.get_sample_cases())
                return

            if path == "/decisions":
                self._send_json(200, {"items": engine.get_decisions()})
                return

            self._send_json(404, {"error": f"Endpoint not found: {path}"})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            print(f"[vercel-api] GET {path} error: {exc}", flush=True)
            self._send_json(500, {"error": "Internal Python engine error."})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = _normalize_api_path(parsed.path)

        try:
            body = self._read_json()
            engine, _ = _get_engine()

            if path == "/score":
                if not isinstance(body, dict):
                    raise ValueError("Body must be a JSON object.")
                features = body.get("features")
                model_id = body.get("modelId")
                if features is None:
                    features = {k: v for k, v in body.items() if k != "modelId"}
                result = engine.score_transaction(features, model_id=model_id)
                self._send_json(200, result)
                return

            if path == "/run-tests":
                self._send_json(200, engine.run_test_suite())
                return

            if path == "/decisions":
                entry = engine.record_decision(body)
                self._send_json(201, entry)
                return

            self._send_json(404, {"error": f"Endpoint not found: {path}"})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc), "exceptionType": "ValueError"})
        except Exception as exc:
            print(f"[vercel-api] POST {path} error: {exc}", flush=True)
            self._send_json(500, {"error": "Internal Python engine error."})
