#!/usr/bin/env python3
"""
Rendu d'une vidéo de DÉMO annotée : modèle ONNX cloud-trained sur une séquence,
avec boîtes de détection, classe, confiance, latence et panneau KPIs en direct.

Sortie : un .mp4 partageable (pas de capture d'écran, 100% reproductible).
Usage : .venv/bin/python scripts/make_demo_video.py --source assets/video/crackers.mp4 \
        --out assets/video/demo_annotee.mp4 --loops 2
ponytail : réutilise config/defects.yaml + best.onnx ; NMS via cv2.dnn (déjà présent).
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

MISSING_DEPS = []

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore
    MISSING_DEPS.append("numpy")

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore
    MISSING_DEPS.append("opencv-python")

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore
    MISSING_DEPS.append("onnxruntime")

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore
    MISSING_DEPS.append("pyyaml")

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config" / "defects.yaml"
ONNX = ROOT / "models" / "best.onnx"


def load_classes():
    with CONFIG.open(encoding="utf-8") as fh:
        d = yaml.safe_load(fh) or {}
    cmap = {}
    for c in d.get("classes", []):
        cmap[int(c["yolo_class"])] = c
    if not cmap:
        raise ValueError("config/defects.yaml: classes vide")
    thr = float(d.get("pipeline", {}).get("default_threshold", 0.5))
    return cmap, thr


def infer(sess, iname, frame, size=640):
    """Retourne (boxes[x,y,w,h px frame], confs, classes, infer_ms). Décodage YOLOv8 vectorisé."""
    assert cv2 is not None and np is not None
    h, w = frame.shape[:2]
    blob = cv2.resize(frame, (size, size))[:, :, ::-1].transpose(2, 0, 1).astype("float32") / 255.0
    t0 = time.perf_counter()
    out = sess.run(None, {iname: blob[None]})[0][0]          # (4+nc, 8400)
    infer_ms = (time.perf_counter() - t0) * 1000             # latence inférence SEULE (honnête)
    preds = out.T                                            # (8400, 4+nc)
    scores = preds[:, 4:]
    cls = scores.argmax(1)
    conf = scores.max(1)
    # ponytail: xywh repère 640 -> pixels frame, vectorisé (pas de boucle Python sur 8400 ancres)
    xy = preds[:, :4]
    sx, sy = w / size, h / size
    x = (xy[:, 0] - xy[:, 2] / 2) * sx
    y = (xy[:, 1] - xy[:, 3] / 2) * sy
    boxes = np.stack([x, y, xy[:, 2] * sx, xy[:, 3] * sy], 1).astype(int).tolist()
    return boxes, conf, cls, infer_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(ROOT / "assets/video/crackers.mp4"))
    ap.add_argument("--out", default=str(ROOT / "assets/video/demo_annotee.mp4"))
    ap.add_argument("--loops", type=int, default=2, help="répétitions de la séquence")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    if MISSING_DEPS:
        print("Dépendances manquantes: " + ", ".join(MISSING_DEPS), file=sys.stderr)
        print("Installez-les dans le venv pour générer la vidéo.", file=sys.stderr)
        return 1
    assert cv2 is not None and np is not None and ort is not None

    if args.loops < 1:
        ap.error("--loops doit être >= 1")
    if not 0.0 <= args.conf <= 1.0:
        ap.error("--conf doit être entre 0 et 1")
    if args.max_frames < 0:
        ap.error("--max-frames doit être >= 0")

    source = Path(args.source)
    if not source.is_file():
        print(f"Source vidéo introuvable: {source}", file=sys.stderr)
        return 1
    if not ONNX.is_file():
        print("best.onnx absent — lance d'abord l'entraînement Colab.", file=sys.stderr); return 1
    try:
        cmap, base_thr = load_classes()
    except Exception as exc:
        print(f"Configuration invalide: {exc}", file=sys.stderr)
        return 1
    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        print(f"Impossible d'ouvrir la source vidéo: {source}", file=sys.stderr)
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if W <= 0 or H <= 0:
        print(f"Dimensions vidéo invalides: {W}x{H}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        print(f"Impossible d'ouvrir la sortie vidéo: {out}", file=sys.stderr)
        return 1

    tot = passed = rejected = 0; lat_sum = 0.0
    for _ in range(args.loops):
        cap = cv2.VideoCapture(str(source))
        while True:
            ok, frame = cap.read()
            if not ok: break
            if args.max_frames and tot >= args.max_frames: break
            boxes, conf, cls, lat = infer(sess, iname, frame)  # lat = inférence seule (honnête)
            keep = cv2.dnn.NMSBoxes(boxes, conf.tolist(), args.conf, 0.45)
            tot += 1; lat_sum += lat

            frame_reject = False
            idxs = np.array(keep).flatten() if len(keep) else []
            for i in idxs:
                c = int(cls[i]); meta = cmap.get(c, {})
                label = meta.get("label", f"cls{c}")
                is_rej = bool(meta.get("reject", False)) and conf[i] >= float(meta.get("confidence_min", base_thr))
                color = (0, 0, 255) if is_rej else (0, 200, 0)
                if is_rej: frame_reject = True
                x, y, bw, bh = boxes[i]
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
                tag = f"{label} {conf[i]:.2f}" + (" REJET" if is_rej else "")
                cv2.putText(frame, tag, (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if frame_reject: rejected += 1
            else: passed += 1

            # Panneau KPIs
            ov = frame.copy()
            cv2.rectangle(ov, (0, 0), (W, 78), (20, 20, 20), -1)
            frame = cv2.addWeighted(ov, 0.55, frame, 0.45, 0)
            fp_rate = 0.0  # vidéo de bons crackers -> faux positifs visibles si rejets
            cv2.putText(frame, "POC Vision Biscuit - detection temps reel (modele cloud-trained, CPU)",
                        (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame,
                        f"frame {tot}  lat {lat:.0f}ms (<200 cible)  PASS {passed}  REJET {rejected}  lat_moy {lat_sum/tot:.0f}ms",
                        (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 180), 2)
            writer.write(frame)
        cap.release()
        if args.max_frames and tot >= args.max_frames: break

    writer.release()
    print(f"OK -> {out} | frames={tot} pass={passed} rejet={rejected} lat_moy={lat_sum/max(tot,1):.0f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
