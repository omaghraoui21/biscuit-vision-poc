#!/usr/bin/env python3
"""Mock HTTP du bras/actionneur de rejet — stdlib uniquement."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_PORT = 8765
DEFAULT_LOG = Path(__file__).resolve().parent.parent / "data" / "reject_arm.jsonl"
MAX_BODY_BYTES = 64 * 1024
LOCAL_ORIGIN_HOSTS = {"localhost", "127.0.0.1", "::1"}


def utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_confidence(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError("confidence must be numeric") from None


def origin_allowed(origin: str | None) -> bool:
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.scheme in {"http", "https"} and (parsed.hostname or "") in LOCAL_ORIGIN_HOSTS


class RejectArmServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class RejectArmHandler(BaseHTTPRequestHandler):
    log_path: Path = DEFAULT_LOG
    reject_count: int = 0
    lock = threading.Lock()

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[reject-arm] " + (fmt % args) + "\n")

    def _send_cors_headers(self) -> None:
        origin = self.headers.get("Origin")
        if origin and origin_allowed(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def _reject_bad_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if origin_allowed(origin):
            return False
        self._send_json(403, {"error": "forbidden_origin"})
        return True

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        if self._reject_bad_origin():
            return
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        if self._reject_bad_origin():
            return
        path = urlparse(self.path).path
        if path == "/health":
            with RejectArmHandler.lock:
                reject_count = RejectArmHandler.reject_count
            self._send_json(200, {
                "status": "ok",
                "service": "reject-arm-mock",
                "reject_count": reject_count,
                "uptime_s": round(time.time() - self.server.start_time, 1),
            })
            return
        if path == "/":
            self._send_json(200, {
                "service": "reject-arm-mock",
                "endpoints": ["GET /health", "POST /reject"],
            })
            return
        self._send_json(404, {"error": "not_found", "path": path})

    def do_POST(self) -> None:
        if self._reject_bad_origin():
            return
        path = urlparse(self.path).path
        if path != "/reject":
            self._send_json(404, {"error": "not_found", "path": path})
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            self._send_json(400, {"error": "invalid_content_length"})
            return
        if length < 0:
            self._send_json(400, {"error": "invalid_content_length"})
            return
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "payload_too_large", "max_bytes": MAX_BODY_BYTES})
            return

        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid_json"})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": "invalid_payload"})
            return

        biscuit_id = payload.get("biscuit_id") or payload.get("id")
        defect = payload.get("defect") or payload.get("defect_type") or "unknown"
        try:
            confidence = parse_confidence(payload.get("confidence", 0))
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        t0 = time.perf_counter()
        # Simulation latence actionneur (cible < 50 ms côté bras)
        time.sleep(0.012)
        actuator_ms = round((time.perf_counter() - t0) * 1000, 2)

        record = {
            "ts": utc_iso(),
            "event": "reject",
            "biscuit_id": biscuit_id,
            "defect": defect,
            "confidence": confidence,
            "actuator_latency_ms": actuator_ms,
            "payload": payload,
        }
        with RejectArmHandler.lock:
            RejectArmHandler.reject_count += 1
            reject_count = RejectArmHandler.reject_count
            record["reject_count"] = reject_count
            append_jsonl(self.log_path, record)

        self._send_json(200, {
            "ok": True,
            "rejected": True,
            "biscuit_id": biscuit_id,
            "actuator_latency_ms": actuator_ms,
            "reject_count": reject_count,
        })
        self.log_message("REJECT id=%s defect=%s conf=%.2f", biscuit_id, defect, confidence)


def self_test() -> None:
    assert parse_confidence("0.42") == 0.42
    assert origin_allowed(None)
    assert origin_allowed("http://localhost:3000")
    assert origin_allowed("http://127.0.0.1:3000")
    assert not origin_allowed("https://example.com")
    assert not origin_allowed("null")
    try:
        parse_confidence("bad")
    except ValueError:
        pass
    else:
        raise AssertionError("bad confidence accepted")
    print("[reject-arm] self-test OK")


def main() -> int:
    parser = argparse.ArgumentParser(description="Mock bras de rejet (HTTP stdlib)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port d'écoute")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="Fichier JSONL")
    parser.add_argument("--self-test", action="store_true", help="Exécute les checks stdlib puis quitte")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return 0

    RejectArmHandler.log_path = args.log.resolve()
    server = RejectArmServer(("127.0.0.1", args.port), RejectArmHandler)
    server.start_time = time.time()

    print(f"[reject-arm] Écoute sur http://127.0.0.1:{args.port}")
    print(f"[reject-arm] POST /reject  |  GET /health")
    print(f"[reject-arm] Logs JSONL → {RejectArmHandler.log_path}")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[reject-arm] Arrêt.")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
