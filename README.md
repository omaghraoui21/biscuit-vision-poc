# POC Vision Industrielle — Biscuits

Proof of concept autonome simulant une ligne de production de biscuits avec inspection visuelle, détection de défauts, rejet automatique et tableau de bord KPI.

Extension optionnelle : **caméra téléphone IP** → **YOLO edge (CPU)** → **bras de rejet mock** (Python stdlib + dépendances optionnelles).

Entraînement **cloud uniquement** (Google Colab T4 gratuit) : Roboflow Universe → ONNX → inférence CPU locale.

## Prérequis

- [Node.js](https://nodejs.org/) 18+ (aucune dépendance npm) — démo HTML
- Python 3.10+ — pipeline edge optionnel
- Dépendances Python optionnelles : `opencv-python`, `onnxruntime` (inférence CPU), `ultralytics`, `pyyaml`
- **GPU** : utilisé uniquement dans Colab pour l'entraînement — pas de CUDA requis en local

## Lancement démo HTML (ponytail)

```bash
node server.js
```

Ouvrir dans le navigateur : **http://localhost:3000**

Port personnalisé :

```bash
PORT=8080 node server.js
```

Alternative sans serveur : ouvrir `index.html` directement dans le navigateur.

La simulation convoyeur fonctionne **sans aucune dépendance Python**.

## Caméra téléphone (prioritaire)

Utilisez votre téléphone comme caméra IP sur le même réseau Wi-Fi que le PC edge :

| Application | URL type |
|-------------|----------|
| **IP Webcam** (Android) | `http://<IP_téléphone>:8080/video` |
| **DroidCam** WiFi | `http://<IP_téléphone>:4747/video` |
| RTSP (selon app) | `rtsp://<IP_téléphone>:8554/live` |

**GoPro** reste compatible en option secondaire via la même interface `--source` et une URL de flux RTSP.

### Pipeline edge (optionnel)

```bash
# Terminal 1 — mock bras de rejet
python3 scripts/reject_arm_mock.py

# Terminal 2 — dry-run (aucune dépendance requise)
python3 scripts/yolo_phone_poc.py --dry-run --frames 10
python3 scripts/yolo_phone_poc.py --dry-run --frames 10 --events-csv /tmp/biscuit-events.csv

# Terminal 2 — caméra téléphone IP
python3 scripts/yolo_phone_poc.py --source http://192.168.1.42:8080/video --frames 100

# Webcam locale (fallback)
python3 scripts/yolo_phone_poc.py --source 0 --frames 50
```

Si `cv2`, `onnxruntime` ou `ultralytics` sont absents, le script affiche des messages clairs et propose `--dry-run`.

### Entraînement cloud → inférence locale (workflow)

1. **Dataset** — `dataset/data.yaml` (modèle fourni : 2 classes `Normal cracker` / `cracked` alignées sur `config/defects.yaml`) ; URL Roboflow Universe en commentaire.
2. **Colab** — ouvrir `notebooks/train_yolo_colab.ipynb` sur [Google Colab](https://colab.research.google.com/) (GPU T4 gratuit).
3. **Roboflow** — renseigner la clé API, télécharger le dataset biscuit/cookie public, entraîner YOLOv8n ~50 epochs.
4. **Export ONNX** — cellule d'export + téléchargement de `best.onnx`.
5. **Installation locale** — placer `models/best.onnx` ou `python3 scripts/fetch_model.py --from /chemin/best.onnx`.
6. **Vérification** — `python3 scripts/fetch_model.py` puis inférence CPU : `python3 scripts/yolo_phone_poc.py --source 0 --frames 10`.

```bash
# Vérifier le modèle cloud
python3 scripts/fetch_model.py

# Vérifier le POC sans dépendances lourdes
python3 scripts/check_poc.py

# Inférence CPU (auto-détecte models/best.onnx si présent)
pip install opencv-python onnxruntime   # optionnel, recommandé
python3 scripts/yolo_phone_poc.py --dry-run --frames 10   # toujours sans deps
```

## Utilisation dashboard

1. **Démarrer** la simulation pour activer le convoyeur.
2. Ajuster les paramètres (vitesse, taux défauts, seuil confiance).
3. Observer la zone d'inspection et le bac de rejet.
4. Consulter le panneau **Pipeline edge** : statut caméra téléphone, YOLO, bras, latence.
5. Lire les **KPIs temps réel** (total, conformes, rejetés, taux rejet, débit, rendement) et le panneau **KPIs vs Cibles** (voir ci-dessous).
6. **Export CSV** : bouton en barre de contrôle — historique complet des inspections simulées. Le pipeline edge trace aussi la confirmation bras (`arm_ok`, latence, message).

### KPIs dashboard — lecture vs cibles

Le panneau latéral affiche deux blocs complémentaires :

- **KPIs temps réel** — compteurs live mis à jour à chaque inspection.
- **KPIs vs Cibles** — métriques simulées comparées aux objectifs POC :

| Métrique | Cible | Interprétation |
|----------|-------|----------------|
| Détection | > 95 % | Vrais positifs sur biscuits réellement défectueux |
| Faux positifs | < 2 % | Rejets à tort sur pièces conformes |
| Latence moy. | < 200 ms | Moyenne des temps d'inspection simulés |
| Latence p95 | < 200 ms | 95e percentile des latences |
| Réduction NC | > 80 % | Part des non-conformités interceptées avant sortie ligne |

Chaque valeur est colorée **vert** si la cible est atteinte, **rouge** sinon. Un **mini-historique** (tableau `t` / `det` / `fp` / `avg` / `p95` / `red`) conserve les 8 derniers échantillons horodatés. Le bouton **Export CSV** exporte l'historique détaillé des inspections.

## Critères POC

| Critère | Objectif | Validation |
|---------|----------|------------|
| Simulation temps réel | Convoyeur animé, biscuits générés en continu | Lancer la ligne, observer le flux |
| Défauts variés | Simulation HTML : 6 familles ; modèle ONNX fourni : conforme / fissuré | Défauts visibles sur les pièces rejetées |
| Décision vision | Score de confiance vs seuil configurable | Ajuster le seuil, mesurer l'impact sur les rejets |
| Rejet automatique | Pièces non conformes écartées vers zone rejet | Vérifier animation et compteur « Rejetés » |
| KPIs | Total, conformes, rejetés, taux rejet, débit, rendement | Valeurs mises à jour en direct |
| Caméra téléphone | Flux IP MJPEG/RTSP via `--source` | Configurer IP Webcam ou DroidCam |
| Entraînement cloud | Colab T4 + Roboflow → ONNX | `notebooks/train_yolo_colab.ipynb` |
| Pipeline YOLO | Inférence CPU ONNX + CSV + HTTP bras | `fetch_model.py` puis `yolo_phone_poc.py` |
| Latence cible | Chaîne complète < 200 ms | Voir panneau latence + logs pipeline |
| Autonomie HTML | Aucune dépendance pour la démo | `node server.js` seul |
| Serveur minimal | `node:http` uniquement | `server.js` sans `package.json` |

## Architecture

```
biscuit-vision-poc/
├── index.html                  # Démo HTML + statuts pipeline edge
├── server.js                   # Serveur HTTP statique
├── config/defects.yaml         # Classes défauts + seuils
├── dataset/data.yaml           # Schéma YOLO réel (2 classes) + URL Roboflow
├── models/best.onnx            # Modèle cloud (après Colab, optionnel)
├── notebooks/
│   └── train_yolo_colab.ipynb  # Entraînement Colab T4 → ONNX
├── scripts/
│   ├── yolo_phone_poc.py       # Pipeline téléphone → YOLO/ONNX CPU → CSV → bras
│   ├── fetch_model.py          # Vérifie / installe best.onnx (stdlib)
│   └── reject_arm_mock.py      # Mock HTTP bras de rejet
├── docs/architecture-poc.md    # Architecture cible détaillée
└── README.md
```

Voir [docs/architecture-poc.md](docs/architecture-poc.md) pour le câblage logique complet.

## Limites connues

- Simulation HTML : scores pseudo-aléatoires (démonstration algorithmique).
- Sans `models/best.onnx`, YOLO utilise un modèle générique ou la simulation.
- Le modèle ONNX fourni distingue 2 classes ; ré-entraîner/remapper pour revenir à 6 familles usine (burn/crack/shape/size/color/packaging).
- Latence réseau caméra téléphone variable selon Wi-Fi.
- Pas de connexion PLC/MES réelle.

## Prochaines étapes (hors POC)

- Fine-tuning sur jeu biscuit usine (remplacer dataset Roboflow public)
- Trigger hardware → GPIO / Modbus éjecteur
- MQTT / OPC-UA vers MES
- Persistance base de données
