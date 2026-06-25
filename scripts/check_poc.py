#!/usr/bin/env python3
"""Checks POC reproductibles — stdlib uniquement."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(label: str, cmd: list[str]) -> bool:
    print(f"[check] {label} ...", flush=True)
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.returncode != 0:
        print(proc.stdout, end="")
        print(f"[check] FAIL {label} (exit {proc.returncode})")
        return False
    print(f"[check] OK {label}")
    return True


def assert_no_stale_docs() -> bool:
    patterns = ("6 classes", "nc: 6", "Schéma YOLO (6", "incl. packaging")
    files = [ROOT / "README.md", ROOT / "docs" / "architecture-poc.md"]
    stale: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for pat in patterns:
            if pat in text:
                stale.append(f"{path.relative_to(ROOT)}: {pat}")
    if stale:
        print("[check] FAIL docs périmées:")
        for item in stale:
            print(f"  {item}")
        return False
    print("[check] OK docs modèle 2 classes")
    return True


def assert_local_video_page() -> bool:
    path = ROOT / "conveyor-video.html"
    text = path.read_text(encoding="utf-8")
    if "youtube.com" in text or "youtu.be" in text:
        print("[check] FAIL conveyor-video dépend encore d'une vidéo externe")
        return False
    missing = [
        rel for rel in ("assets/video/crackers.mp4",
                        "assets/video/demo_POC_biscuit.mp4",
                        "assets/video/demo_annotee.mp4")
        if rel in text and not (ROOT / rel).is_file()
    ]
    if missing:
        print("[check] FAIL assets vidéo absents: " + ", ".join(missing))
        return False
    print("[check] OK convoyeur vidéo local")
    return True


def main() -> int:
    checks: list[tuple[str, list[str]]] = [
        ("Python syntax", [PY, "-m", "py_compile",
                           "scripts/fetch_model.py",
                           "scripts/reject_arm_mock.py",
                           "scripts/yolo_phone_poc.py",
                           "scripts/make_demo_video.py",
                           "scripts/check_poc.py"]),
        ("fetch_model self-test", [PY, "scripts/fetch_model.py", "--self-test"]),
        ("reject arm self-test", [PY, "scripts/reject_arm_mock.py", "--self-test"]),
        ("YOLO pipeline self-test", [PY, "scripts/yolo_phone_poc.py", "--self-test"]),
        ("model present", [PY, "scripts/fetch_model.py"]),
    ]

    if shutil.which("node"):
        checks.extend([
            ("server syntax", ["node", "--check", "server.js"]),
            ("server self-test", ["node", "server.js", "--self-test"]),
        ])
    else:
        print("[check] FAIL node absent")
        return 1

    ok = True
    for label, cmd in checks:
        ok = run(label, cmd) and ok

    with tempfile.TemporaryDirectory() as td:
        csv_path = str(Path(td) / "events.csv")
        ok = run("YOLO dry-run isolated",
                 [PY, "scripts/yolo_phone_poc.py", "--dry-run", "--frames", "3",
                  "--events-csv", csv_path]) and ok
        if ok:
            rows = Path(csv_path).read_text(encoding="utf-8").splitlines()
            if len(rows) != 4:
                print(f"[check] FAIL CSV dry-run lignes={len(rows)} attendu=4")
                ok = False
            elif not {"arm_ok", "arm_latency_ms", "arm_message"}.issubset(set(rows[0].split(","))):
                print("[check] FAIL CSV dry-run sans colonnes bras")
                ok = False
            else:
                print("[check] OK CSV dry-run")

    ok = assert_no_stale_docs() and ok
    ok = assert_local_video_page() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
