# Architecture POC — Vision Biscuit (Téléphone IP / YOLO / Edge / Bras / BI)

## Vue d'ensemble

```
┌──────────────────┐  Roboflow API   ┌──────────────┐  GPU T4 (gratuit)  ┌─────────────┐
│ Roboflow         │ ──────────────► │ Google Colab │ ─────────────────► │ best.onnx   │
│ Universe (public)│                 │ train_yolo   │   ~50 epochs       │ export ONNX │
└──────────────────┘                 └──────────────┘                    └──────┬──────┘
                                                                                 │ copie locale
┌─────────────────┐   MJPEG/RTSP   ┌──────────────┐   inférence CPU   ┌─────────▼───────┐
│ Téléphone       │ ─────────────► │ Edge PC      │ ────────────────► │ Décision        │
│ (caméra IP)     │   30 fps       │ (yolo_phone) │   onnxruntime     │ REJET / OK      │
│ DroidCam/IP Web │                │              │   < 120 ms        │                 │
└─────────────────┘                └──────────────┘                   └────────┬────────┘
        │                                                                │
        │ option secondaire                                              │
        ▼                                                                │
┌─────────────────┐                                                      │
│ GoPro / autre   │  URL flux compatible                                 │
│ flux RTSP       │                                                      │
└─────────────────┘                                                      │
                     ┌───────────────────────────────────────────────────┼──────────────┐
                     │                                                   │              │
                     ▼                                                   ▼              ▼
              ┌─────────────┐                                    ┌─────────────┐ ┌──────────┐
              │ CSV events  │                                    │ POST /reject│ │ Dashboard│
              │ data/*.csv  │                                    │ bras mock   │ │ index.html│
              └─────────────┘                                    └─────────────┘ └──────────┘
                                                                         │
                                                                         ▼
                                                                 ┌─────────────┐
                                                                 │ Actionneur  │
                                                                 │ pneumatique │
                                                                 └─────────────┘
```

## Chaîne de traitement

### Entraînement cloud (GPU Colab uniquement)

| Étape | Composant | Fichier / outil | Notes |
|-------|-----------|------------------|-------|
| 0a. Schéma classes | 2 classes modèle fourni | `dataset/data.yaml` + `config/defects.yaml` | `Normal cracker`, `cracked` ; cible usine extensible à 6 familles |
| 0b. Dataset public | Roboflow Universe | URL en commentaire `data.yaml` | Clé API Roboflow |
| 0c. Entraînement | YOLOv8n ~50 epochs | `notebooks/train_yolo_colab.ipynb` | GPU T4 Colab gratuit |
| 0d. Export | ONNX CPU | cellule export Colab | `models/best.onnx` |
| 0e. Installation | Copie / vérif locale | `scripts/fetch_model.py` | stdlib uniquement |

> **GPU** : utilisé **uniquement** dans Google Colab pour l'entraînement. L'edge PC infère en **CPU** via `onnxruntime` (optionnel).

### Pipeline edge (inférence locale)

| Étape | Composant | Fichier / outil | Budget temps |
|-------|-----------|------------------|--------------|
| 1. Acquisition | Téléphone caméra IP (MJPEG/RTSP) | `scripts/yolo_phone_poc.py --source URL` | 0–33 ms (30 fps) |
| 2. Inférence | YOLOv8 ONNX CPU (`models/best.onnx`) | `onnxruntime` ou fallback `ultralytics` | 40–120 ms |
| 3. Décision | Seuils par classe (`config/defects.yaml`) | logique Python existante | < 5 ms |
| 4. Événement | Append CSV traçabilité | `data/events.csv` | < 2 ms |
| 5. Rejet | HTTP POST vers bras | `scripts/reject_arm_mock.py` | < 50 ms |
| **Total cible** | | | **< 200 ms** |

### Workflow numéroté (cloud → edge)

1. Choisir le dataset public Roboflow Universe (commentaire `roboflow_universe:` dans `dataset/data.yaml`).
2. Ouvrir `notebooks/train_yolo_colab.ipynb` dans Google Colab, activer le runtime GPU.
3. Renseigner `ROBOFLOW_API_KEY`, télécharger le dataset, entraîner YOLOv8n.
4. Exporter en ONNX, télécharger `best.onnx`.
5. Placer dans `models/best.onnx` (`python3 scripts/fetch_model.py --from …`).
6. Vérifier : `python3 scripts/fetch_model.py`.
7. Lancer l'inférence CPU : `python3 scripts/yolo_phone_poc.py --source <URL_téléphone>`.
8. Le dashboard `index.html` affiche le badge **cloud-trained** ou **simulation** selon la présence du fichier.

## Caméra téléphone (prioritaire)

| App | URL type | Notes |
|-----|----------|-------|
| IP Webcam (Android) | `http://<IP>:8080/video` | Mode « Vision par ordinateur » |
| DroidCam WiFi | `http://<IP>:4747/video` | Client + serveur sur même LAN |
| RTSP générique | `rtsp://<IP>:8554/live` | Selon app / firmware |
| GoPro (secondaire) | `rtsp://<IP>:8554/live` | Compatible via `--source` |

## Câblage logique

```
config/defects.yaml
    ├── classes[]          → mapping YOLO class_id → libellé défaut
    ├── confidence_min     → seuil par classe
    ├── camera.source      → URL téléphone IP par défaut
    ├── pipeline.reject_arm_url → http://127.0.0.1:8765/reject
    └── pipeline.reject_timeout_ms → timeout bras avant fallback/log d'échec

dataset/data.yaml
    ├── nc: 2, names[]       → classes réelles du modèle fourni
    └── roboflow_universe:  → URL dataset public

notebooks/train_yolo_colab.ipynb
    ├── pip ultralytics + roboflow (Colab)
    ├── download Universe → train yolov8n → export ONNX
    └── téléchargement best.onnx

scripts/fetch_model.py
    ├── vérifie models/best.onnx (taille, présence)
    └── --from copie locale (stdlib)

scripts/yolo_phone_poc.py
    ├── --source URL|0      → caméra téléphone IP ou webcam
    ├── auto models/best.onnx → onnxruntime CPU (prioritaire)
    ├── fallback ultralytics → yolov8n.pt ou .onnx
    ├── --dry-run           → sans cv2/YOLO/HTTP
    └── sortie → data/events.csv

scripts/reject_arm_mock.py
    ├── POST /reject  { biscuit_id, defect, confidence }
    ├── GET  /health  → statut pour dashboard
    └── logs → data/reject_arm.jsonl

index.html (démo autonome)
    ├── Simulation convoyeur (inchangée)
    ├── Panneau statut Caméra téléphone / YOLO / Bras / Latence
    └── Schéma architecture intégré
```

## Modes de fonctionnement

### Mode A — Démo HTML seule (ponytail)

```bash
node server.js
```

Aucune dépendance Python. Simulation convoyeur + statuts simulés.

### Mode B — Pipeline edge (optionnel)

```bash
# Terminal 1 — bras mock
python3 scripts/reject_arm_mock.py

# Terminal 2 — pipeline (dry-run sans deps)
python3 scripts/yolo_phone_poc.py --dry-run --frames 10

# Terminal 2 — caméra téléphone IP
python3 scripts/yolo_phone_poc.py --source http://192.168.1.42:8080/video --frames 100

# GoPro secondaire (même interface --source)
python3 scripts/yolo_phone_poc.py --source rtsp://192.168.1.50:8554/live --frames 100
```

### Mode C — Hybride

Dashboard HTML ouvert + mock bras actif → le panneau « Bras de rejet » passe en **EN LIGNE** via polling `GET /health`.

## Classes de défauts

Définies dans `config/defects.yaml`, alignées sur le modèle ONNX fourni :

| ID | Libellé | Seuil min |
|----|---------|-----------|
| normal | Conforme | 0.50 |
| cracked | Fissuré | 0.50 |

La simulation HTML conserve 6 familles visuelles pour la démonstration. Pour une
recette usine, ré-entraîner le modèle puis étendre `dataset/data.yaml` et
`config/defects.yaml` avec les classes validées.

## Intégration BI (cible)

Les CSV (`data/events.csv`, `data/reject_arm.jsonl`) sont conçus pour ingestion batch :

- Power BI / Grafana : connecteur fichier ou agent léger
- Champs clés : `timestamp`, `decision`, `defect_label`, `confidence`, `latency_ms`

## Évolutions hors POC

- Fine-tuning sur jeu biscuit usine (dataset propriétaire Roboflow)
- Trigger hardware encoder → GPIO / Modbus vers éjecteur
- Synchronisation convoyeur (encodeur ligne) pour position rejet
- MQTT / OPC-UA vers MES

## Integration ligne industrielle

Caméra : téléphone IP (MJPEG/RTSP) POC vs industrielle GigE Vision / GenICam (trigger hardware, SDK GenICam, haute résolution/fréquence, stroboscope).

Déclenchement : logiciel vs encodeur convoyeur (A/B/Z) pour trigger acquisition synchronisé + calcul position biscuit.

Actionneur : mock HTTP POC vs signal OPC-UA ou MQTT vers PLC (Siemens/Beckhoff/etc). PLC pilote éjecteur pneumatique / vérin rejet.

Budget temps réponse détaillé (< 200 ms total acquisition + inférence + décision + actionnement) :

- Acquisition + transfert : 5–40 ms
- Inférence ONNX (CPU/edge) : 30–80 ms
- Décision / log : <5 ms
- Décision→gateway→PLC scan→actionneur : 20–60 ms
- Marge : viser <180 ms pour respect position rejet sur ligne.

Compat IT/OT : réseau OT isolé (IEC 62443), passerelle edge (firewall / broker MQTT unidirectionnel ou data diode). Edge PC sur OT/DMZ. Pas d'accès direct IT vers PLC.

Schéma :

```
[Encodeur] ─trigger──► [Caméra GigE/GenICam]
                          │
                          ▼
                   [Edge PC inférence]
                          │ decision
                          ▼
               [Gateway IT/OT (OPC-UA/MQTT)]
                          │
Réseau OT isolé ──────────┼──► [PLC] ──► [Actionneur rejet]
        (aucun accès direct IT→PLC)
```
