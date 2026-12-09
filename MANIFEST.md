# Manifeste des entrées

Ce fichier liste tout ce qui entre dans les chiffres de l'article : les données (fichiers exacts, sous-ensembles, partitions), les modèles et les versions des logiciels, avec leurs empreintes SHA-256. Les empreintes complètes sont dans `manifest/` :

| Fichier | Contenu | Vérifier |
|---|---|---|
| `manifest/inputs.sha256` | Données à télécharger : les 5 vidéos Xiph, et les fichiers du jeu de Partanen utilisés (85 vecteurs, 85 boîtes, 25 vidéos de test), chemins tels que les scripts les placent | `sha256sum -c manifest/inputs.sha256` depuis la racine (les fichiers absents sont signalés) |
| `manifest/archives.sha256` | Archives d'origine non fournies : HollywoodHeads, SCUT-HEAD A et B | `sha256sum -c manifest/archives.sha256` dans le dossier des archives |
| `manifest/repo_files.sha256` | Modèles, poids, binaire Kvazaar, correctif et données fournis dans le dépôt | `sha256sum -c manifest/repo_files.sha256` |

## Code et date des mesures

Le dépôt a été créé le 06/12/2026, après les mesures : il n'existe pas de commit qui date de la nuit de mesure. La nuit 3 (toutes les mesures sur Xiph de l'article) a tourné du 30/11/2026 22:57 au 01/12/2026 04:38. Le dossier de cette nuit (non versionné, 6 Go) garde sa configuration et les empreintes des modèles, ce qui permet de relier le dépôt à la mesure :

- **Modèles :** les 8 empreintes enregistrées cette nuit-là dans `environment.txt` (5 détecteurs ONNX, 3 poids des ViT) sont identiques à celles des fichiers du dépôt.
- **Configurations :** `night3.yaml` et `night3_bg.yaml` copiés dans le dossier de la nuit sont identiques à `partanen/configs/`, aux commentaires près.
- **Code de mesure :** `partanen/vcm/` et les scripts qui mesurent (`run_experiment.py`, `collect_receiver.py`, `vit_xiph.py`, `export_outputs.py`) ont la même logique que le code de la nuit ; seuls des commentaires et deux imports inutilisés ont changé. Les scripts de synthèse (tableaux, figures, transmission simulée) ont évolué après la nuit : ils relisent les mesures enregistrées sans rien mesurer.
- **Contrôle :** sur une copie propre du dépôt, les tests passent, la passe de précision et le ViT tournent, et la réplication de Partanen redonne exactement nos résultats de précision.

## Données

### Vidéos Xiph (chaîne VCM, figure 4(c, d) de Partanen)

Source : `https://media.xiph.org/video/derf/y4m/`, fichiers placés dans `data/xiph_well_known/`. 1280×720, 60 images/s, 830 826 065 octets chacun.

| Fichier | SHA-256 | Utilisé pour |
|---|---|---|
| `vidyo1_720p_60fps.y4m` | `ff0f8788…1e941052` | Nuit 3 (360p, 720p, 1080p) ; Partanen 4(c, d) |
| `vidyo4_720p_60fps.y4m` | `39fac7f3…e7888fe2` | Nuit 3 (360p, 720p, 1080p) ; Partanen 4(c, d) |
| `KristenAndSara_1280x720_60.y4m` | `02da5c25…c3a4508e` | Nuit 3 (720p) ; Partanen 4(c, d) |
| `Johnny_1280x720_60.y4m` | `412eef72…520b2517` | Partanen 4(c, d) seulement |
| `vidyo3_720p_60fps.y4m` | `16a1b1e4…250e58d9` | Partanen 4(c, d) seulement |

**Sous-ensemble :** les 240 premières images de chaque vidéo (`frames: 240`). Le 360p et le 1080p sont fabriqués par FFmpeg (`scale`, filtre Lanczos), en YUV 4:2:0 (`partanen/vcm/data.py`). La nuit 3 utilise 7 séquences : vidyo1 et vidyo4 aux trois résolutions, KristenAndSara à 720p. La précision est calculée sur 30 images par séquence (une image sur 8, à partir de l'image 4).

**Têtes de référence :** `data/xiph_well_known/heads/heads_flip.csv` (détections brutes du YOLOv8m de têtes, image et miroir, `colab/1_preparation/head_detect.py`), nettoyées en `heads_clean.csv` et `detections/` par `partanen/clean_heads.py` (refait à l'identique sur la copie propre). Elles sont dans le dépôt.

### Jeu de données de Partanen et al. (réplication, réentraînement du suiveur)

Source : `https://ultravideo.fi/head_tracking_dataset.zip` (27 339 061 000 octets, 85 vidéos a1–a85 en 1920×1080, 29 824 images). Les scripts n'en extraient que le nécessaire dans `data/head_tracking/`.

| Partie | Fichiers | Utilisé pour |
|---|---|---|
| `motion/a1.mv` … `a85.mv`, `detections/a1.txt` … `a85.txt` | 85 + 85 (`fetch_dataset.py`) | Entraînement (a1–a47) et test (a48–a85) du suiveur |
| `videos/<seq>_1920x1080_30.yuv` | 25 vidéos de test (`fetch_video.py`) : a48, a49, a51–a58, a60–a62, a64, a65, a67–a71, a75, a76, a78, a83, a85 | Vecteurs de notre Kvazaar (`kvazaar_eval.py`), tableau II et figure 5 (a48) |

**Partitions :** celles du papier, a1–a47 entraînement et a48–a85 test. Les poids `tracker_kvz_allqp_seed*` utilisés dans la chaîne VCM sont réappris sur a1–a47 réencodées par notre Kvazaar aux QP 27, 32, 37 et 42 (`colab/1_preparation/tracker_retrain.py`) ; aucune vidéo Xiph n'y entre.

### HollywoodHeads (expériences Colab : YOLO qui lit la carte de QP, ViT à jetons RoI)

Source : `https://www.di.ens.fr/willow/research/headdetection/`, archive `HollywoodHeads.zip` (5 755 744 131 octets, SHA-256 `f4fbb317…4ae8200e`). Le serveur est parfois lent.

**Partitions :** les splits val et test officiels ne contiennent que des images isolées ; on découpe donc les 15 films du split train officiel, par film : `mov_001`–`mov_012` entraînement, `mov_013` validation, `mov_014`–`mov_015` test. Clips de 32 images consécutives, tirés au hasard (graine 0) : 600 entraînement, 80 validation, 120 test. La liste exacte des images de chaque clip est dans `data/hh_vit/clips.json`. QP de chaque clip tiré entre 27 et 47 (graine 0), balayage de QP sur les 120 clips de test.

**Fourni dans le dépôt :** les 120 clips de test encodés à QP 37 et 42 (`data/hh_vit/npz/`), qui servent à la mesure d'énergie du ViT sur le portable, et les poids entraînés (`results_colab/`).

### SCUT-HEAD A et B (entraînement de notre YOLOv8s uniquement)

Source officielle : `https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release`, qui renvoie vers Google Drive et Baidu (usage de recherche). Liens Google Drive utilisés par `colab/1_preparation/head_train.py` :

| Archive | Identifiant Drive | Taille (octets) | SHA-256 |
|---|---|---|---|
| `SCUT_HEAD_Part_A.zip` | `1yaOF9os5wPVNNG4GVzNyULLVe74vdrBE` | 178 870 310 | `2a1a0e2a…216a61c9` |
| `SCUT_HEAD_Part_B.zip` | `1LZ_KlTPStDEcqycfqUkDkqQ-aNMMC3cl` | 292 102 089 | `02afedc5…6c340a98` |

Vérifiés le 06/12/2026. Google Drive affiche d'abord une page « impossible de rechercher des virus » au lieu du fichier : il faut cliquer sur « Télécharger quand même », ou utiliser `https://drive.usercontent.google.com/download?id=<identifiant>&export=download&confirm=t`, ou `gdown` (ce que fait le script).

**Partitions :** `trainval.txt` de chaque partie pour l'entraînement (A 1 500 + B 1 905 = 3 405 images), `test.txt` pour la validation (500 + 500 = 1 000 images), comme dans le journal d'entraînement. YOLOv8s Ultralytics, 100 époques, 640 px, lot 32, graine 0.

**Aucun chiffre de l'article ne relit SCUT-HEAD** : il n'a servi qu'à produire `tools/head_detector/yolo-head-small.onnx`, fourni, dont l'empreinte est celle enregistrée la nuit des mesures.

## Modèles

| Modèle | Fichier | SHA-256 | Origine |
|---|---|---|---|
| YOLOv8n de têtes (émetteur, tâche) | `tools/head_detector/yolo-head-nano.onnx` | `899aac90…4993b4c5` | Hugging Face `trysem/YOLOv8_head_detector` (MIT) |
| YOLOv8s de têtes (tâche) | `tools/head_detector/yolo-head-small.onnx` | `8fb00382…dbe2ef35`* | Entraîné par nous (SCUT-HEAD, voir plus haut) |
| YOLOv8m de têtes (tâche, têtes de référence) | `tools/head_detector/yolo-head-medium.onnx` | `19ae628e…2aaa3e63` | Hugging Face `trysem/YOLOv8_head_detector` (MIT) |
| ViT `V_full`, `V_drop`, `V_mix` | `results_colab/vit_20261122/weights/*/best.pt` | voir `manifest/repo_files.sha256` | Entraînés par nous sur HollywoodHeads à partir de `hustvl/yolos-tiny` |
| Suiveur de Partanen | `results_partanen/weights/*.pt` | voir `manifest/repo_files.sha256` | Entraînés par nous (3 graines) |

\* Empreinte complète : `8fb0038270d84c3479a3189e8ec8f1045fdcf79d78b48f8629b9ebe7dbe2ef35`.

## Logiciels (versions de la nuit 3)

| Logiciel | Version |
|---|---|
| Système | Arch Linux, noyau 7.3.4, Intel Core i5-1135G7, turbo coupé, gouverneur powersave |
| Python | 3.14.10 |
| Bibliothèques | `requirements.txt` (versions exactes : numpy 2.4.6, torch 2.14.1, openvino 2026.4.1, ultralytics 8.4.183, transformers 5.24.0, …) |
| FFmpeg | n9.0.2 |
| Kvazaar | v2.3.2 (commit `6040962`) avec `partanen/kvazaar_mv_dump.patch` (SHA-256 `efda31b2…3aa1bd52`) ; binaire fourni `tools/kvazaar_install/bin/kvazaar` |
