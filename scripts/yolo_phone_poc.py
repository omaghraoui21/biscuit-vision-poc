#!/usr/bin/env python3
"""
Pipeline optionnel : caméra téléphone IP / webcam → YOLO (ultralytics) → décision → CSV → bras mock.

Source prioritaire : téléphone en caméra IP (DroidCam, IP Webcam, RTSP, MJPEG URL).
GoPro ou autre flux URL reste compatible via --source.

Dépendances optionnelles : opencv-python (cv2), ultralytics, pyyaml.
Fonctionne en --dry-run sans aucune dépendance externe.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config" / "defects.yaml"
DEFAULT_CSV = ROOT / "data" / "events.csv"
DEFAULT_ONNX = ROOT / "models" / "best.onnx"

# Exemples de sources téléphone (voir README)
PHONE_SOURCE_EXAMPLES = [
    "http://192.168.1.42:8080/video",       # IP Webcam (Android)
    "http://192.168.1.42:4747/video",       # DroidCam WiFi
    "rtsp://192.168.1.42:8554/live",        # RTSP générique
    "0",                                     # webcam locale (fallback)
]

CV2_AVAILABLE = False
YOLO_AVAILABLE = False
YAML_AVAILABLE = False
ONNXRUNTIME_AVAILABLE = False

try:
    import cv2  # type: ignore
    CV2_AVAILABLE = True
except ImportError:
    cv2 = None  # type: ignore

try:
    from ultralytics import YOLO  # type: ignore
    YOLO_AVAILABLE = True
except ImportError:
    YOLO = None  # type: ignore

try:
    import yaml  # type: ignore
    YAML_AVAILABLE = True
except ImportError:
    yaml = None  # type: ignore

try:
    import onnxruntime as ort  # type: ignore
    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ort = None  # type: ignore


def log(msg: str) -> None:
    print(f"[yolo-phone] {msg}", flush=True)


class ConfigError(ValueError):
    pass


def warn_missing_deps() -> list[str]:
    missing = []
    if not CV2_AVAILABLE:
        missing.append("opencv-python (cv2) — pip install opencv-python")
    if not YOLO_AVAILABLE:
        missing.append("ultralytics — pip install ultralytics")
    if not YAML_AVAILABLE:
        missing.append("pyyaml — pip install pyyaml")
    return missing


def load_config(path: Path) -> dict[str, Any]:
    if YAML_AVAILABLE and path.exists():
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh)  # type: ignore[union-attr]
        return data or {}

    log("pyyaml absent — configuration par défaut en mémoire")
    return {
        # ponytail: fallback calé sur best.onnx réel {0: Normal, 1: cracked} — voir config/defects.yaml
        "classes": [
            {"id": "normal", "label": "Conforme", "yolo_class": 0, "reject": False, "confidence_min": 0.50},
            {"id": "cracked", "label": "Fissuré", "yolo_class": 1, "reject": True, "confidence_min": 0.50},
        ],
        "pipeline": {
            "default_threshold": 0.72,
            "max_latency_ms": 200,
            "reject_arm_url": "http://127.0.0.1:8765/reject",
            "reject_timeout_ms": 150,
            "events_csv": str(DEFAULT_CSV),
        },
        "camera": {
            "source": "http://192.168.1.42:8080/video",
            "fps_target": 30,
        },
    }


def _float_range(value: Any, name: str, min_value: float, max_value: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} doit être numérique") from None
    if not min_value <= num <= max_value:
        raise ConfigError(f"{name} doit être entre {min_value:g} et {max_value:g}")
    return num


def validate_config(config: dict[str, Any]) -> None:
    classes = config.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ConfigError("classes doit être une liste non vide")

    seen: set[int] = set()
    for i, cls in enumerate(classes):
        if not isinstance(cls, dict):
            raise ConfigError(f"classes[{i}] doit être un objet")
        for key in ("id", "label", "yolo_class"):
            if key not in cls:
                raise ConfigError(f"classes[{i}].{key} manquant")
        try:
            yolo_class = int(cls["yolo_class"])
        except (TypeError, ValueError):
            raise ConfigError(f"classes[{i}].yolo_class doit être entier") from None
        if yolo_class in seen:
            raise ConfigError(f"yolo_class dupliqué: {yolo_class}")
        seen.add(yolo_class)
        _float_range(cls.get("confidence_min", config.get("pipeline", {}).get("default_threshold", 0.72)),
                     f"classes[{i}].confidence_min", 0.0, 1.0)
        if "reject" in cls and not isinstance(cls["reject"], bool):
            raise ConfigError(f"classes[{i}].reject doit être booléen")

    pipeline = config.get("pipeline", {})
    if not isinstance(pipeline, dict):
        raise ConfigError("pipeline doit être un objet")
    _float_range(pipeline.get("default_threshold", 0.72), "pipeline.default_threshold", 0.0, 1.0)
    _float_range(pipeline.get("max_latency_ms", 200), "pipeline.max_latency_ms", 1.0, 60000.0)
    _float_range(pipeline.get("reject_timeout_ms", 150), "pipeline.reject_timeout_ms", 1.0, 60000.0)

    reject_url = str(pipeline.get("reject_arm_url", "http://127.0.0.1:8765/reject"))
    parsed = urllib.parse.urlparse(reject_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError("pipeline.reject_arm_url doit être une URL HTTP(S)")


def class_map(config: dict[str, Any]) -> dict[int, dict[str, Any]]:
    mapping: dict[int, dict[str, Any]] = {}
    for cls in config.get("classes", []):
        mapping[int(cls["yolo_class"])] = cls
    return mapping


def parse_source(raw: str) -> str | int:
    """Convertit index numérique ; conserve URL RTSP/MJPEG/http."""
    if raw.isdigit():
        return int(raw)
    return raw


def is_url_source(source: str | int) -> bool:
    if isinstance(source, int):
        return False
    return source.startswith(("http://", "https://", "rtsp://", "rtmp://"))


CANONICAL_CSV_HEADERS = [
    "timestamp", "frame_id", "biscuit_id", "defect_id", "defect_label",
    "class_id", "confidence", "decision", "latency_ms",
    "arm_ok", "arm_latency_ms", "arm_message",
    "source", "dry_run",
]


def _upgrade_legacy_csv_header(path: Path) -> None:
    """Migre les anciens CSV vers le schéma canonique sans perdre les lignes."""
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    if not fieldnames or fieldnames == CANONICAL_CSV_HEADERS:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CANONICAL_CSV_HEADERS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_event_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    if not write_header:
        _upgrade_legacy_csv_header(path)
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CANONICAL_CSV_HEADERS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def call_reject_arm(url: str, payload: dict[str, Any], dry_run: bool, timeout_s: float = 0.15) -> tuple[bool, float, str]:
    if dry_run:
        return True, 0.0, "dry-run (pas d'appel HTTP)"

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp.read()
        ms = (time.perf_counter() - t0) * 1000
        return True, ms, f"HTTP {resp.status}"
    except (TimeoutError, OSError, urllib.error.URLError) as exc:
        ms = (time.perf_counter() - t0) * 1000
        reason = getattr(exc, "reason", exc)
        return False, ms, str(reason)


def decide(detections: list[dict[str, Any]], cmap: dict[int, dict[str, Any]], default_thr: float) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for det in detections:
        cls_id = int(det["class_id"])
        conf = float(det["confidence"])
        meta = cmap.get(cls_id)
        if not meta or not meta.get("reject", True):
            continue
        thr = float(meta.get("confidence_min", default_thr))
        if conf >= thr and (best is None or conf > best["confidence"]):
            best = {
                "defect_id": meta["id"],
                "defect_label": meta["label"],
                "class_id": cls_id,
                "confidence": conf,
                "threshold": thr,
            }
    return best


def simulate_detections(frame_id: int) -> list[dict[str, Any]]:
    import random
    if random.random() > 0.12:
        return []
    cls = random.randint(0, 1)  # ponytail: 2 classes réelles {0: normal, 1: cracked}
    return [{"class_id": cls, "confidence": round(random.uniform(0.55, 0.95), 3)}]


def run_yolo(model: Any, frame: Any) -> list[dict[str, Any]]:
    results = model(frame, verbose=False)
    detections: list[dict[str, Any]] = []
    for r in results:
        boxes = getattr(r, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            detections.append({
                "class_id": int(box.cls[0]),
                "confidence": float(box.conf[0]),
            })
    return detections


def resolve_onnx_path(model_arg: str) -> Path | None:
    """Retourne le chemin ONNX cloud si présent (auto-détection models/best.onnx)."""
    if model_arg.endswith(".onnx"):
        p = Path(model_arg)
        return p if p.is_absolute() else ROOT / p
    if DEFAULT_ONNX.is_file() and DEFAULT_ONNX.stat().st_size >= 1024:
        return DEFAULT_ONNX
    return None


def load_onnx_session(path: Path) -> Any:
    assert ort is not None
    # ponytail: CPUExecutionProvider seul — pas de GPU local ; plafond ~120 ms/frame T4-export
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run_onnx(session: Any, frame: Any) -> list[dict[str, Any]]:
    """Inférence YOLOv8 ONNX CPU — post-traitement minimal (pas de NMS lourd)."""
    assert cv2 is not None
    inp = session.get_inputs()[0]
    # ponytail: taille fixe 640 — sortie Colab standard ; plafond si modèle custom autre imgsz
    size = 640
    if inp.shape and len(inp.shape) == 4 and isinstance(inp.shape[2], int):
        size = inp.shape[2]

    img = cv2.resize(frame, (size, size))
    blob = img[:, :, ::-1].transpose(2, 0, 1).astype("float32") / 255.0
    blob = blob[None, ...]

    out = session.run(None, {inp.name: blob})[0]
    # Format YOLOv8 : (1, 4+nc, N) — on transpose pour parcourir les ancres
    if out.ndim == 3:
        preds = out[0] if out.shape[0] == 1 else out
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T
    else:
        return []

    detections: list[dict[str, Any]] = []
    for row in preds:
        scores = row[4:]
        if scores.size == 0:
            continue
        cls_id = int(scores.argmax())
        conf = float(scores[cls_id])
        if conf >= 0.25:
            detections.append({"class_id": cls_id, "confidence": conf})
    return detections


def open_camera(source: str | int) -> Any:
    assert cv2 is not None
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        hint = ""
        if isinstance(source, str) and is_url_source(source):
            hint = (
                " Vérifiez que le téléphone et le PC sont sur le même réseau, "
                "que l'app caméra IP est active, et que l'URL MJPEG/RTSP est correcte."
            )
        raise RuntimeError(f"Impossible d'ouvrir la source : {source}.{hint}")
    return cap


def describe_source(source: str | int) -> str:
    if isinstance(source, int):
        return f"webcam index {source}"
    if is_url_source(source):
        if ":8080" in source or ":4747" in source:
            return f"caméra téléphone IP ({source})"
        if "gopro" in source.lower() or ":8554" in source:
            return f"flux URL secondaire ({source})"
        return f"flux URL ({source})"
    return str(source)


def self_test() -> None:
    sample = {
        "classes": [
            {"id": "normal", "label": "Conforme", "yolo_class": 0, "reject": False, "confidence_min": 0.50},
            {"id": "cracked", "label": "Fissuré", "yolo_class": 1, "reject": True, "confidence_min": 0.50},
        ],
        "pipeline": {
            "default_threshold": 0.72,
            "max_latency_ms": 200,
            "reject_arm_url": "http://127.0.0.1:8765/reject",
            "reject_timeout_ms": 150,
        },
    }
    validate_config(sample)
    assert decide([{"class_id": 1, "confidence": 0.8}], class_map(sample), 0.72)["defect_id"] == "cracked"
    assert decide([{"class_id": 0, "confidence": 0.99}], class_map(sample), 0.72) is None
    with tempfile.TemporaryDirectory() as td:
        csv_path = Path(td) / "events.csv"
        csv_path.write_text("timestamp,frame_id,biscuit_id,decision\nx,1,B1,OK\n", encoding="utf-8")
        append_event_csv(csv_path, {"timestamp": "x", "frame_id": 2, "biscuit_id": "B2", "decision": "OK"})
        header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert header == CANONICAL_CSV_HEADERS
    bad = {"classes": [{"id": "x", "label": "X", "yolo_class": 0}, {"id": "y", "label": "Y", "yolo_class": 0}]}
    try:
        validate_config(bad)
    except ConfigError:
        pass
    else:
        raise AssertionError("duplicate yolo_class accepted")
    print("[yolo-phone] self-test OK")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pipeline caméra téléphone/YOLO → décision → CSV → bras mock",
        epilog="Exemples --source : " + " | ".join(PHONE_SOURCE_EXAMPLES),
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source", type=str, default=None,
                        help="Source vidéo : URL MJPEG/RTSP téléphone, ou index webcam (ex. 0)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Simule détections et pipeline, sans cv2/YOLO/HTTP réel")
    parser.add_argument("--frames", type=int, default=5, help="Frames à traiter (0 = boucle)")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                        help="Poids ultralytics ou .onnx ; auto-détecte models/best.onnx si présent")
    parser.add_argument("--no-camera", action="store_true", help="Pas de capture, simulation pure")
    parser.add_argument("--events-csv", type=Path, default=None,
                        help="Chemin CSV de sortie (par défaut: config pipeline.events_csv)")
    parser.add_argument("--self-test", action="store_true", help="Exécute les checks stdlib puis quitte")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.frames < 0:
        parser.error("--frames doit être >= 0")

    missing = warn_missing_deps()
    if missing:
        log("Dépendances optionnelles manquantes :")
        for m in missing:
            log(f"  • {m}")
        if not args.dry_run:
            log("Relancez avec --dry-run pour tester sans installation.")
            log("  python3 scripts/yolo_phone_poc.py --dry-run --frames 10")

    try:
        config = load_config(args.config.resolve())
        validate_config(config)
    except Exception as exc:
        log(f"Configuration invalide : {exc}")
        return 2

    pipeline = config.get("pipeline", {})
    camera_cfg = config.get("camera", {})
    cmap = class_map(config)
    default_thr = float(pipeline.get("default_threshold", 0.72))
    reject_url = str(pipeline.get("reject_arm_url", "http://127.0.0.1:8765/reject"))
    reject_timeout_s = float(pipeline.get("reject_timeout_ms", 150)) / 1000.0
    csv_path = args.events_csv or Path(pipeline.get("events_csv", str(DEFAULT_CSV)))
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path

    raw_source = args.source if args.source is not None else camera_cfg.get("source", "0")
    camera_source = parse_source(str(raw_source))
    use_camera = not args.no_camera and CV2_AVAILABLE and not args.dry_run
    onnx_path = resolve_onnx_path(args.model) if not args.dry_run else None
    inference_mode = "simulated"

    if not CV2_AVAILABLE and not args.no_camera and not args.dry_run:
        log("cv2 absent — bascule en mode simulation (--no-camera implicite)")
        use_camera = False

    model = None
    onnx_session = None
    cap = None

    if not args.dry_run and onnx_path is not None:
        if ONNXRUNTIME_AVAILABLE and CV2_AVAILABLE:
            log(f"Inférence CPU ONNX (cloud-trained) : {onnx_path}")
            onnx_session = load_onnx_session(onnx_path)
            inference_mode = "onnx"
        elif YOLO_AVAILABLE:
            log(f"onnxruntime absent — fallback ultralytics sur {onnx_path}")
            log("  pip install onnxruntime  (recommandé pour CPU local)")
            model = YOLO(str(onnx_path))
            inference_mode = "ultralytics-onnx"
        else:
            log(f"best.onnx présent ({onnx_path}) mais onnxruntime/ultralytics absents — simulation")
            log("  pip install onnxruntime  ou  pip install ultralytics")
    elif not args.dry_run and YOLO_AVAILABLE:
        log(f"Chargement modèle YOLO : {args.model}")
        model = YOLO(args.model)
        inference_mode = "ultralytics"
    elif not args.dry_run:
        log("Aucun moteur d'inférence — détections simulées")
        log("  Entraînez sur Colab (notebooks/train_yolo_colab.ipynb) puis placez models/best.onnx")

    if use_camera:
        log(f"Ouverture source : {describe_source(camera_source)}")
        cap = open_camera(camera_source)

    max_frames = args.frames
    frame_id = 0
    log(f"Démarrage (dry_run={args.dry_run}, source={describe_source(camera_source)}, frames={max_frames or '∞'})")

    try:
        while max_frames == 0 or frame_id < max_frames:
            t0 = time.perf_counter()
            frame_id += 1

            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    log("Fin de flux ou perte de connexion caméra téléphone")
                    break
            else:
                frame = None

            if onnx_session is not None and frame is not None:
                detections = run_onnx(onnx_session, frame)
            elif model is not None and frame is not None:
                detections = run_yolo(model, frame)
            else:
                detections = simulate_detections(frame_id)

            decision_meta = decide(detections, cmap, default_thr)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)

            biscuit_id = f"B{frame_id:06d}"
            arm_ok: bool | str = ""
            arm_ms: float | str = ""
            arm_msg = ""
            if decision_meta:
                decision = "REJET"
                payload = {
                    "biscuit_id": biscuit_id,
                    "defect": decision_meta["defect_id"],
                    "defect_label": decision_meta["defect_label"],
                    "confidence": decision_meta["confidence"],
                    "latency_ms": latency_ms,
                }
                ok_arm, arm_ms, arm_msg = call_reject_arm(reject_url, payload, args.dry_run, reject_timeout_s)
                arm_ok = ok_arm
                log(
                    f"#{frame_id} REJET {decision_meta['defect_label']} "
                    f"conf={decision_meta['confidence']:.2f} lat={latency_ms}ms arm={arm_msg}"
                )
                if not ok_arm:
                    log(f"  ⚠ bras rejet non confirmé ({round(arm_ms, 2)}ms)")
            else:
                decision = "OK"
                # ponytail: montrer la détection top même sur PASS (démo : le modèle "voit" le biscuit conforme)
                if detections:
                    top = max(detections, key=lambda d: d["confidence"])
                    tm = cmap.get(int(top["class_id"]))
                    tlabel = tm["label"] if tm else f"cls{top['class_id']}"
                    log(f"#{frame_id} OK [{tlabel} {top['confidence']:.2f}] lat={latency_ms}ms")
                else:
                    log(f"#{frame_id} OK (aucune détection) lat={latency_ms}ms")

            append_event_csv(csv_path, {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "frame_id": frame_id,
                "biscuit_id": biscuit_id,
                "defect_id": decision_meta["defect_id"] if decision_meta else "",
                "defect_label": decision_meta["defect_label"] if decision_meta else "",
                "class_id": decision_meta["class_id"] if decision_meta else "",
                "confidence": decision_meta["confidence"] if decision_meta else "",
                "decision": decision,
                "latency_ms": latency_ms,
                "arm_ok": arm_ok,
                "arm_latency_ms": round(arm_ms, 2) if isinstance(arm_ms, float) else arm_ms,
                "arm_message": arm_msg,
                "source": inference_mode,
                "dry_run": args.dry_run,
            })

            if latency_ms > float(pipeline.get("max_latency_ms", 200)):
                log(f"  ⚠ latence {latency_ms}ms > budget 200ms")

            if max_frames != 1 and cap is None:
                time.sleep(0.05)

    except KeyboardInterrupt:
        log("Interruption clavier")
    finally:
        if cap is not None:
            cap.release()

    log(f"Événements CSV → {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
