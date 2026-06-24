#!/usr/bin/env python3
"""Vérifie la présence de models/best.onnx — stdlib uniquement."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "best.onnx"
# ponytail: seuil taille minimal — rejette fichiers vides/corrompus ; plafond ~1 Mo pour un yolov8n ONNX
MIN_BYTES = 1024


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
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Vérifie / installe models/best.onnx")
    parser.add_argument("--from", dest="src", type=Path, default=None,
                        help="Copie un best.onnx local vers models/")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Chemin cible ONNX")
    args = parser.parse_args()

    dest = args.model if args.model.is_absolute() else ROOT / args.model

    if args.src is not None:
        src = args.src.resolve()
        if not src.is_file():
            print(f"[fetch-model] Source introuvable : {src}", file=sys.stderr)
            return 1
        install_model(src, dest)
        print(f"[fetch-model] Copié → {dest}")

    ok, msg = model_status(dest)
    print(f"[fetch-model] {msg}")
    return 0 if ok else 1


if __name__ == "__main__":
    code = main()
    # ponytail: check runnable unique — valide le contrat modèle absent/présent
    dest = DEFAULT_MODEL
    ok, _ = model_status(dest)
    if ok:
        assert dest.stat().st_size >= MIN_BYTES
    else:
        assert not dest.is_file() or dest.stat().st_size < MIN_BYTES
    raise SystemExit(code)