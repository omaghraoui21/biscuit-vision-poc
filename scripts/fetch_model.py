#!/usr/bin/env python3
"""Vérifie la présence de models/best.onnx — stdlib uniquement."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "best.onnx"
# ponytail: seuil taille minimal — rejette fichiers vides/corrompus ; plafond ~1 Mo pour un yolov8n ONNX
MIN_BYTES = 1024


def resolve_model_path(path: Path) -> Path:
    dest = path if path.is_absolute() else ROOT / path
    resolved = dest.resolve()
    if not path.is_absolute():
        try:
            resolved.relative_to(ROOT)
        except ValueError:
            raise ValueError(f"Chemin modèle hors projet refusé : {path}") from None
    if resolved.suffix.lower() != ".onnx":
        raise ValueError(f"Extension ONNX requise : {resolved}")
    return resolved


def model_status(path: Path) -> tuple[bool, str]:
    if not path.is_file():
        return False, (
            f"Modèle absent : {path}\n"
            "→ Entraînez sur Google Colab (GPU T4 gratuit) :\n"
            "  1. Ouvrir notebooks/train_yolo_colab.ipynb dans Colab\n"
            "  2. Renseigner la clé API Roboflow, lancer les cellules\n"
            "  3. Télécharger best.onnx et le placer dans models/\n"
            "  Ou copier un ONNX existant : python3 scripts/fetch_model.py --from /chemin/best.onnx"
        )
    size = path.stat().st_size
    if size < MIN_BYTES:
        return False, f"Fichier trop petit ({size} o < {MIN_BYTES} o) : {path}"
    return True, f"OK — {path} ({size:,} o)"


def install_model(src: Path, dest: Path) -> None:
    ok, msg = model_status(src)
    if not ok:
        raise ValueError(f"Source invalide : {msg}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=dest.name + ".", suffix=".tmp", dir=dest.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        shutil.copy2(src, tmp)
        ok, msg = model_status(tmp)
        if not ok:
            raise ValueError(f"Copie invalide : {msg}")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def self_test() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src = root / "best.onnx"
        src.write_bytes(b"0" * MIN_BYTES)
        dest = root / "models" / "best.onnx"
        install_model(src, dest)
        ok, _ = model_status(dest)
        assert ok

        bad = root / "bad.onnx"
        bad.write_bytes(b"too-small")
        before = dest.read_bytes()
        try:
            install_model(bad, dest)
        except ValueError:
            pass
        else:
            raise AssertionError("modèle trop petit accepté")
        assert dest.read_bytes() == before

    try:
        resolve_model_path(Path("../outside.onnx"))
    except ValueError:
        pass
    else:
        raise AssertionError("chemin relatif hors projet accepté")
    print("[fetch-model] self-test OK")


def main() -> int:
    parser = argparse.ArgumentParser(description="Vérifie / installe models/best.onnx")
    parser.add_argument("--from", dest="src", type=Path, default=None,
                        help="Copie un best.onnx local vers models/")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Chemin cible ONNX")
    parser.add_argument("--self-test", action="store_true", help="Exécute les checks stdlib puis quitte")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return 0

    try:
        dest = resolve_model_path(args.model)
    except ValueError as exc:
        print(f"[fetch-model] {exc}", file=sys.stderr)
        return 2

    if args.src is not None:
        src = args.src.resolve()
        if not src.is_file():
            print(f"[fetch-model] Source introuvable : {src}", file=sys.stderr)
            return 1
        try:
            install_model(src, dest)
        except ValueError as exc:
            print(f"[fetch-model] {exc}", file=sys.stderr)
            return 1
        print(f"[fetch-model] Copié → {dest}")

    ok, msg = model_status(dest)
    print(f"[fetch-model] {msg}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
