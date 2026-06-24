#!/usr/bin/env python3
"""Mock HTTP du bras/actionneur de rejet — stdlib uniquement."""

from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_PORT = 8765
DEFAULT_LOG = Path(__file__).resolve().parent.parent / "data" / "reject_arm.jsonl"


def utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class RejectArmHandler(BaseHTTPRequestHandler):
    log_path: Path = DEFAULT_LOG
    reject_count: int = 0

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[reject-arm] " + (fmt % args) + "\n")

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/health":
            self._send_json(200, {
                "status": "ok",
                "service": "reject-arm-mock",
                "reject_count": RejectArmHandler.reject_count,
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
        path = urlparse(self.path).path
        if path != "/reject":
            self._send_json(404, {"error": "not_found", "path": path})
            return

        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid_json"})
            return

        biscuit_id = payload.get("biscuit_id") or payload.get("id")
        defect = payload.get("defect") or payload.get("defect_type") or "unknown"
        confidence = float(payload.get("confidence", 0))

        t0 = time.perf_counter()
        # Simulation latence actionneur (cible < 50 ms côté bras)
        time.sleep(0.012)
        actuator_ms = round((time.perf_counter() - t0) * 1000, 2)

        RejectArmHandler.reject_count += 1
        record = {
            "ts": utc_iso(),
            "event": "reject",
            "biscuit_id": biscuit_id,
            "defect": defect,
            "confidence": confidence,
            "actuator_latency_ms": actuator_ms,
            "reject_count": RejectArmHandler.reject_count,
            "payload": payload,
        }
        append_jsonl(self.log_path, record)

        self._send_json(200, {
            "ok": True,
            "rejected": True,
            "biscuit_id": biscuit_id,
            "actuator_latency_ms": actuator_ms,
            "reject_count": RejectArmHandler.reject_count,
        })
        self.log_message("REJECT id=%s defect=%s conf=%.2f", biscuit_id, defect, confidence)


def main() -> int:
    parser = argparse.ArgumentParser(description="Mock bras de rejet (HTTP stdlib)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port d'écoute")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="Fichier JSONL")
    args = parser.parse_args()

    RejectArmHandler.log_path = args.log.resolve()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), RejectArmHandler)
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