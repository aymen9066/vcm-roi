# VCM-ROI : codage vidéo pour machines par régions d'intérêt, consommation d'énergie de bout en bout

Code du projet.

La chaîne reprend celle de Partanen et al. (*Motion-Vector-Driven Lightweight ROI Tracking for Real-Time Saliency-Guided Video Encoding*) :

1. **Émetteur, trouver les têtes :** un détecteur YOLOv8n une image sur 64, et entre deux détections, le réseau de suivi de Partanen déplace les boîtes avec les vecteurs de mouvement de l'encodeur.
2. **Carte de QP :** QP de base sur les blocs de 64×64 qui touchent une tête, QP + 12 ailleurs.
3. **Encodage :** Kvazaar (HEVC).
4. **Décodage :** FFmpeg.
5. **Modèle de tâche :** détecteur de têtes YOLOv8n, s ou m, sur chaque image ou une image sur K.

L'énergie de chaque étape est mesurée au compteur RAPL du processeur, et comparée au même pipeline sans RoI (codage uniforme).

Les données utilisées (fichiers exacts, partitions, versions, empreintes SHA-256) sont décrites dans [`MANIFEST.md`](MANIFEST.md).

## Organisation

| Dossier ou fichier | Contenu |
|---|---|
| `partanen/vcm/` | **La chaîne**, une brique par fichier (voir ci-dessous). C'est le cœur du code. |
| `partanen/scripts/` | Lancement de la nuit de mesures, tableaux, figures, export des données. |
| `partanen/configs/` | Réglages de chaque exécution (vidéos, QP, émetteurs, modèles), en YAML. |
| `partanen/tests/` | Tests rapides (moins d'une minute). |
| `partanen/kvazaar_mv_dump.patch` | Petit correctif qui fait écrire à Kvazaar ses vecteurs de mouvement (sans changer le flux). |
| `partanen/tracker.py`, `train_eval.py`, `kvazaar_eval.py`, `well_known.py`, `paper_format.py`, `make_report.py`, `energy_bench.py` (avec `energy_meter.py` à la racine), `fetch_*.py` | Réplication du réseau de suivi de Partanen (entraînement, évaluation, comparaison avec son article). |
| `partanen/clean_heads.py` | Fabrication des têtes de référence des vidéos Xiph (détections nettoyées). |
| `colab/` | Code exécuté sur Google Colab (GPU), rangé par expérience : `1_preparation/` (têtes de référence, YOLOv8s, réentraînement du suiveur), `2_yolo_carte_qp/`, `3_vit_jetons_roi/`, `4_comparaisons/` (DynamicViT, Arena, CodecSight, cache de la RoI). Voir [`colab/README.md`](colab/README.md). |
| `results_colab/` | Résultats des expériences Colab, un dossier daté par expérience, avec les poids des modèles utilisés pour les mesures d'énergie. |
| `data/xiph_well_known/heads/heads_clean.csv` | Têtes de référence des vidéos Xiph (boîtes par image). |
| `results_partanen/weights/` | Poids du réseau de suivi (3 graines) : `tracker_seed*` appris sur les vecteurs des auteurs, `tracker_kvz_allqp_seed*` réappris sur les vecteurs de notre Kvazaar (utilisés pour les résultats). |
| `mesures/` | Résultats de la nuit 3 (ceux du rapport) en CSV lisibles, avec les données brutes dans `mesures/brut/` (voir « Résultats de la nuit 3 »). |
| `quality_maps/` | Cartes de qualité au QP 37 : vidéo (`.mp4`) et une image (`.jpg`) par vidéo, résolution et émetteur. |

### Les briques de la chaîne (`partanen/vcm/`)

| Fichier | Rôle |
|---|---|
| `data.py` | Vidéos Xiph à 360p, 720p et 1080p ; lecture des têtes de référence. |
| `roi.py` | Émetteur : détecteur périodique, et détecteur + suivi de Partanen en boucle fermée. |
| `tracking.py` | Réseau de suivi de Partanen appliqué à une vidéo (lecture des vecteurs, déplacement des boîtes). |
| `allocation.py` | Carte de QP par bloc de 64×64. |
| `encoder.py` | Encodage Kvazaar (y compris en boucle fermée) et décodage FFmpeg. |
| `task.py` | Détecteurs de têtes (OpenVINO) et calcul du mAP (pycocotools). |
| `receiver.py` | Récepteur qui ne lance le modèle de tâche qu'une image sur K. |
| `quality.py`, `fidelity.py`, `metrics.py` | PSNR/SSIM, mesures machine à machine, BD-rate. |
| `measure.py` | Compteur RAPL, puissance de repos, repos entre les étapes. |
| `experiment.py` | Les deux passes : précision (tous les QP) et énergie (étapes mesurées une à une). |
| `paths.py` | Emplacements des fichiers et des modèles. |

Chaque fichier commence par un en-tête qui dit ce qu'il fait et pourquoi ; les commentaires sont en français.

## Noms dans le code et dans le rapport

| Dans le code | Dans le rapport |
|---|---|
| `uniform` | codage uniforme |
| `yolo_k64_track_qpmap` | RoI, seuil 0,25 (réglage de base) |
| `yolo_k64_track_c05_qpmap` | RoI, seuil 0,05 |
| `yolo_k64_track_bg16_qpmap` | RoI, fond à + 16 |
| `head_n`, `head_s`, `head_m` | YOLOv8n, YOLOv8s, YOLOv8m |
| `rx8`, `rx16` | K = 8, K = 16 (modèle de tâche une image sur K) |
| `roi`, `alloc`, `enc`, `dec`, `task`, `track` | trouver les têtes, carte de QP, encodage, décodage, modèle de tâche, suivi au récepteur |
| `V_full`, `V_drop`, `V_mix` | ViT normal, ViT à jetons RoI, ViT à jetons RoI + fond grossier |

## Installation

Testé sous Arch Linux, processeur Intel Core i5-1135G7, Python 3.14. Toutes les commandes se lancent depuis la racine du dépôt.

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

FFmpeg doit être installé (`ffmpeg` dans le PATH).

### Fichiers fournis avec le code

Les modèles et le binaire de Kvazaar sont dans le dépôt, déjà à leur place (le plus gros, `yolo-head-medium.onnx`, fait 99 Mo). `partanen/vcm/paths.py` les cherche relativement à la racine : il n'y a rien à configurer.

| Emplacement | Contenu | Taille |
|---|---|---|
| `tools/kvazaar_install/bin/kvazaar` | Kvazaar 2.3.2 avec le correctif des vecteurs, compilé pour Linux x86-64 (dépend seulement de la bibliothèque C) | 3 Mo |
| `tools/head_detector/` | Détecteurs de têtes : `yolo-head-nano.onnx` (émetteur et tâche), `yolo-head-small.onnx`, `yolo-head-medium.onnx` ; variantes `int8/`, `yolo-head-small-320.onnx`, `yolo-head-small-160.onnx` ; poids PyTorch de YOLOv8s (`yolo-head-small.pt`) | 300 Mo |
| `results_colab/vit_20261122/weights/` | Les trois ViT (`V_full`, `V_drop`, `V_mix`), avec `eval_all.csv` (leur précision sur Colab) et `laptop_energy/` (leur énergie sur le portable) | 75 Mo |
| `results_colab/vit_20261207/` | Comparaisons du 07/12 : DynamicViT final (`dynamic_final/D_rho07/best.pt`), jetons choisis par les règles d'Arena et de CodecSight (`baselines/*_masks.npz`), cache de la RoI (`cache/`), énergie (`laptop_energy/`), tableau final `compare_equal_bitrate.csv` | 87 Mo |
| `results_colab/qp_yolo_20261121/runs/B_uniform_*_s0/` | YOLOv8n affiné sur HollywoodHeads (640 et 320), référence CNN de la mesure d'énergie du ViT | 12 Mo |
| `data/hh_vit/npz/` | Extraits de test HollywoodHeads encodés (flux et cartes de QP), pour la mesure d'énergie du ViT | 7 Mo |

Le ViT part du modèle public `hustvl/yolos-tiny`, que la bibliothèque `transformers` télécharge une fois depuis Hugging Face au premier chargement (connexion internet nécessaire la première fois).

**Kvazaar 2.3.2 avec le correctif des vecteurs** (seulement si le binaire fourni ne tourne pas sur votre machine, par exemple avec une bibliothèque C plus ancienne) :

```bash
git clone --depth 1 --branch v2.3.2 https://github.com/ultravideo/kvazaar.git tools/kvazaar
```

```bash
git -C tools/kvazaar apply ../../partanen/kvazaar_mv_dump.patch
```

```bash
cd tools/kvazaar && ./autogen.sh && ./configure --prefix=$PWD/../kvazaar_install --disable-shared && make -j4 && make install
```

**Vidéos Xiph** (`Johnny_1280x720_60.y4m`, `KristenAndSara_1280x720_60.y4m`, `vidyo1_720p_60fps.y4m`, `vidyo3_720p_60fps.y4m`, `vidyo4_720p_60fps.y4m`), à placer dans `data/xiph_well_known/`. Elles se téléchargent depuis la collection de tests de Xiph (`https://media.xiph.org/video/derf/y4m/`). Le code coupe lui-même les 240 premières images et fabrique les versions 360p et 1080p.

**Origine des détecteurs** (déjà fournis, voir le tableau ci-dessus) : `yolo-head-nano.onnx` et `yolo-head-medium.onnx` sont des modèles publics (dépôt Hugging Face `trysem/YOLOv8_head_detector`) ; `yolo-head-small.onnx` est notre YOLOv8s entraîné sur SCUT-HEAD (`colab/1_preparation/head_train.py`) ; les variantes INT8 et à entrée réduite se refabriquent avec `partanen/scripts/prepare_models.py`.

## Vérifier l'installation

```bash
.venv/bin/python partanen/tests/test_vcm.py
```

```bash
.venv/bin/python partanen/tests/test_tracker.py
```

Le premier test couvre la carte de QP, l'encodage et le décodage, PSNR/SSIM, les mesures machine à machine, le décodage YOLO et le suivi ; il se termine par une série de lignes `OK`.

## Refaire les mesures du rapport

La mesure d'énergie lit le compteur RAPL et demande une machine calme. Avant chaque lancement (les droits reviennent à chaque redémarrage) :

```bash
sudo chmod -R a+r /sys/class/powercap/intel-rapl*
```

```bash
echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
```

Chargeur branché, applications fermées, de préférence dans une console texte sans bureau. Essai rapide (une vidéo 360p de 32 images, environ 10 minutes) :

```bash
CONFIG=night3_smoke partanen/scripts/run_night3.sh
```

Nuit complète (environ 6 heures sur notre pc) :

```bash
partanen/scripts/run_night3.sh
```

Le script vérifie d'abord les conditions (compteur lisible, turbo coupé, secteur, mémoire, disque), puis enchaîne les étapes numérotées en expliquant chacune dans le terminal et dans `run.log`. Tout est écrit dans un dossier daté `results_partanen/6_vcm/<date_heure>/`, jamais réécrit. Une étape en échec n'arrête pas les suivantes.

Mesure séparée des coûts du récepteur et du ViT sur le portable (environ 45 minutes) :

```bash
partanen/scripts/run_rx_clean.sh
```

## D'où vient chaque figure du rapport

Toutes les figures sont écrites dans `<dossier daté>/night3/night3_figures/`.

| Figure (nom du fichier) | Section du rapport | Script |
|---|---|---|
| `1_map_vs_bitrate` | 3.1 Débit et précision | `night3_figures.py` |
| `11_sender_energy` | 3.2 Énergie de l'émetteur | `night3_extra_figures.py` |
| `10_total_energy_qp37_1080p`, `10_total_energy_pair_roi32_uni37_1080p`, `10_total_energy_qp37` | 3.3 Énergie totale | `night3_total_energy.py` |
| `13_models_equal_bitrate` | 3.4 Même bande passante | `night3_extra_figures.py` |
| `transmission_qp32` | 3.5 Transmission (simulée) | `transmission_model.py` |
| `12_trackers_qp37` | 3.6.1 Remplir les images intermédiaires | `night3_extra_figures.py` |
| `7_receiver_one_in_k` | 3.6.2 Une image sur K | `night3_figures.py` |
| `4_machine_to_machine`, `8_psnr_ssim` | 3.8 Machine à machine | `night3_figures.py` |
| `6_vit_xiph`, `9_vit_energy_xiph` | 3.9 ViT | `night3_figures.py` (données : `vit_xiph.py`) |

Les tableaux CSV lisibles (`mesures/`, colonnes décrites ci-dessous) sont produits par `export_professor_data.py`.

## Résultats de la nuit 3 (`mesures/`, `quality_maps/`)

Les mesures qui ont servi au rapport, pour les lire sans rien relancer. Elles viennent de la nuit du 30/11 au 01/12 (`results_partanen/6_vcm/20261130_225701/`, dossier non versionné) ; les vidéos Xiph sont coupées à 240 images, à 360p, 720p et 1080p.

Valeurs communes à plusieurs fichiers :

| Colonne | Valeurs |
|---|---|
| `methode` | `uniforme` (codage uniforme), `roi_seuil_0.25` (RoI, réglage de base), `roi_seuil_0.05` (détecteur de l'émetteur au seuil 0,05), `roi_fond_plus16` (fond à QP + 16 au lieu de + 12) |
| `modele` | modèle de tâche au récepteur : `YOLOv8n`, `YOLOv8s`, `YOLOv8m` |
| `K` | le modèle de tâche tourne une image sur K, le suivi remplit les autres (K = 1 : chaque image) |
| `qp` | QP de base (27 à 47 pour la précision ; 32 et 37 pour l'énergie) |
| `ic95_mJ` | demi-largeur de l'intervalle de confiance à 95 % sur les répétitions |

| Fichier | Une ligne par | Contenu |
|---|---|---|
| `energie_par_etape.csv` | vidéo, émetteur, QP, étape (et modèle, K) | Énergie nette (repos soustrait) en mJ par image de chaque étape mesurée seule : `trouver_les_tetes`, `carte_de_qp`, `encodage`, `decodage`, `modele_de_tache`, `suivi_recepteur` ; 3 répétitions |
| `energie_totale.csv` | vidéo, émetteur, QP, modèle, K | Énergie de la chaîne sans transmission : émetteur, décodage, modèle de tâche et suivi, total en mJ par image |
| `precision.csv` | vidéo, émetteur, QP, modèle, K | Débit, mAP et mAP50 contre les têtes de référence ; fidélité aux détections sur la vidéo non compressée (mAP, F1, IoU) ; écart des caractéristiques internes du modèle, sur toute l'image et sur les têtes (%) |
| `qualite_image.csv` | vidéo, émetteur, QP | Débit, part de l'image protégée, PSNR et SSIM sur l'image, les têtes et le fond |
| `reference_video_non_compressee.csv` | vidéo, modèle | mAP de chaque modèle sur la vidéo non compressée (plafond) |
| `suivi_recepteur_qp37.csv` | vidéo, émetteur, modèle, K, façon de remplir | mAP sur les 240 images à QP 37 selon la façon de remplir les images intermédiaires : `modele_sur_chaque_image`, `boites_immobiles`, `vecteur_moyen`, `suivi_partanen` |
| `transmission_simulee.csv` | QP, résolution, émetteur RoI | Énergie émetteur + décodage des deux codages, kbit par image, coût par bit au-delà duquel la RoI est rentable (`seuil_rentabilite_nJ_par_bit`), écart total en % pour Wi-Fi 6, 5G mmWave, 5G bande basse, 4G LTE et LoRa |
| `vit_precision.csv` | vidéo, émetteur, QP, version du ViT, têtes comptées | AP, AP50, rappel et précision du ViT normal (`vit_normal`) et du ViT à jetons RoI (`vit_jetons_roi`), sur toutes les têtes ou seulement celles dans la RoI ; part des jetons gardés |
| `vit_energie.csv` | version, flux, tour de mesure | Durée, puissance de repos, énergie brute et nette du ViT en mJ par image (QP 37), part des jetons gardés |
| `brut/` | | Fichiers bruts de la nuit, tels qu'écrits par le code (noms du code, voir « Noms dans le code et dans le rapport ») : `energy.csv`, `quality.csv`, `quality_fond16.csv`, `original.csv`, `vit_xiph.csv`, `vit_xiph_energy.csv` |

`quality_maps/` : pour chaque vidéo, résolution et émetteur RoI (`yolo_k64_track_qpmap` = seuil 0,25, `yolo_k64_track_c05_qpmap` = seuil 0,05), la vidéo décodée au QP 37 avec la carte de qualité par-dessus (vert = blocs de 64×64 gardés à la qualité normale, boîte + marge ; rouge = fond dégradé ; en blanc, les boîtes de l'émetteur), et l'image qui contient le plus de boîtes (`.jpg`).

## Réplication de Partanen et al. (EUSIPCO 2024)

Avant la chaîne VCM, nous avons refait l'article de Partanen (réseau de suivi par vecteurs de mouvement) avec ses données publiques. Nos résultats de référence sont dans le dépôt (`results_partanen/1_supplied_vectors/` à `5_well_known/`, `figures/`) : une nouvelle exécution doit retrouver les mêmes chiffres de précision (vérifié sur une copie propre du dépôt : écart nul), seuls les temps de calcul changent d'une machine à l'autre.

**Données.** Le jeu de données des auteurs (`https://ultravideo.fi/head_tracking_dataset.zip`, 27 Go, 85 vidéos a1 à a85 : a1–a47 entraînement, a48–a85 test). Il n'est pas nécessaire de tout télécharger : les scripts lisent l'archive à distance et n'en extraient que ce qu'il faut, dans `data/head_tracking/`.

| Commande | Ce qu'elle fait | Durée, place |
|---|---|---|
| `.venv/bin/python partanen/fetch_dataset.py` | Vecteurs de mouvement (`motion/`) et boîtes (`detections/`) des 85 vidéos | 90 Mo téléchargés, 11,6 Go une fois extraits |
| `.venv/bin/python partanen/fetch_video.py --hours 1` | Vidéos brutes de test (a48 d'abord), une par une jusqu'à la limite de temps ; seulement pour `kvazaar_eval.py` et `paper_format.py` | environ 0,9 Go par vidéo |

Les vidéos Xiph de la figure 4(c, d) sont les mêmes que pour la chaîne VCM (voir « Installation »).

**Étapes**, dans l'ordre, depuis la racine du dépôt :

| Commande | Résultat | Comparer avec |
|---|---|---|
| `.venv/bin/python partanen/train_eval.py eval --seed 0` (puis `--seed 1`, `--seed 2`) | Suivi sur a48–a85 avec les vecteurs des auteurs, intervalles 32 à 256 : sans suivi, moyenne, réseau proposé (poids fournis) | `results_partanen/1_supplied_vectors/per_video_seed*.csv` |
| `.venv/bin/python partanen/make_report.py` | Tableau de synthèse et comparaison avec la figure 4 du papier | `1_supplied_vectors/summary.csv`, `figures/fig4_comparison.png` |
| `.venv/bin/python partanen/kvazaar_eval.py --qps 37` | Le même suivi avec les vecteurs de notre Kvazaar, sur les vidéos de test téléchargées | `2_kvazaar_vectors/per_video.csv` (nos 25 vidéos y sont listées) |
| `.venv/bin/python partanen/paper_format.py` | Tableau II (temps de calcul), figures 4(a, b) et 5 au format du papier ; YOLOv8n COCO téléchargé automatiquement par Ultralytics | `4_paper_format/` (les temps dépendent de la machine) |
| `.venv/bin/python partanen/clean_heads.py` puis `.venv/bin/python partanen/well_known.py` | Figure 4(c, d) : les 5 vidéos Xiph, à partir des détections de têtes fournies (`data/xiph_well_known/heads/heads_flip.csv`) | `5_well_known/fig4_cd.csv` |
| `.venv/bin/python partanen/energy_bench.py all` | Temps et énergie RAPL de Kvazaar, du suiveur et de YOLOv8n sur a48 (mêmes droits RAPL que plus haut, machine calme, environ 25 min) | `3_energy/energy_a48.csv` |

Pour réentraîner le réseau (moins de 3 minutes par graine sur le processeur) : `.venv/bin/python partanen/train_eval.py all --seed 0`. Attention, cela remplace `results_partanen/weights/tracker_seed0.pt` (`git checkout results_partanen/weights` pour revenir aux poids fournis) ; une autre graine (`--seed 7`) écrit un nouveau fichier.

## Sources des données et des modèles

| Élément | Source | Utilisé pour |
|---|---|---|
| Vidéos Xiph | `https://media.xiph.org/video/derf/y4m/` | Toute la chaîne VCM, figure 4(c, d) de Partanen |
| Jeu de données de Partanen | `https://ultravideo.fi/head_tracking_dataset.zip` | Réplication de Partanen, réentraînement du suiveur (`colab/1_preparation/tracker_retrain.py`) |
| Détecteurs de têtes YOLOv8n et YOLOv8m | Hugging Face `trysem/YOLOv8_head_detector` (fournis dans `tools/head_detector/`) | Émetteur et modèles de tâche |
| SCUT-HEAD A et B | `https://github.com/HCIILAB/SCUT-HEAD-Dataset-Release` (liens Google Drive et Baidu des auteurs, usage de recherche) | Seulement l'entraînement de notre YOLOv8s (`colab/1_preparation/head_train.py`) ; le modèle obtenu est fourni (`tools/head_detector/yolo-head-small.onnx`), aucune mesure ne relit SCUT-HEAD |
| HollywoodHeads | `https://www.di.ens.fr/willow/research/headdetection/` (serveur parfois lent) | Seulement les expériences Colab (YOLO qui lit la carte de QP, ViT à jetons RoI) ; les extraits de test encodés et les poids sont fournis (`data/hh_vit/`, `results_colab/`) |
| YOLOS-Tiny | Hugging Face `hustvl/yolos-tiny`, téléchargé au premier chargement | Point de départ des ViT |

## Expériences sur Colab (`colab/`)

Le détail de chaque dossier et l'ordre des scripts sont dans [`colab/README.md`](colab/README.md).

Le carnet `colab/vcm_roi_experiments.ipynb` enchaîne les étapes, avec une explication avant chaque cellule :
- **A.** Préparation de la machine : Kvazaar au même commit que le portable, et contrôle que Colab produit les mêmes flux.
- **B.** Test du YOLO qui lit la carte de QP.
- **C.** Test du ViT à jetons RoI.
- **D.** Comparaisons avec l'état de l'art.
- **E.** Annexe sur les têtes que l'émetteur rate.

Ces scripts lisent et écrivent sur Google Drive (chemins en tête de chaque fichier) et sont faits pour tourner dans ce carnet. L'énergie des ViT se mesure sur le portable :
- `colab/3_vit_jetons_roi/vcm_vit_energy.py` ;
- `colab/4_comparaisons/vcm_vit_energy_baselines.py`.

## Comparaison avec DynamicViT, Arena et CodecSight (`results_colab/vit_20261207/`)

Le cadre est le même pour toutes les méthodes :
- modèle de départ : YOLOS-Tiny affiné sur HollywoodHeads ;
- test : les 120 extraits de test (2 films), au même balayage de QP ;
- réglages : tous choisis sur le film de validation ;
- énergie : processeur du portable (RAPL), jetons vraiment retirés, en mJ par image.

Valeurs à débit égal (130 kb/s), interpolées sur le logarithme du débit :

| Méthode | Qui choisit les jetons | AP toutes les têtes | AP têtes dans la RoI | GFLOPs | Énergie (mJ/image) |
|---|---|---|---|---|---|
| ViT complet, flux uniforme | personne | 32,8 | 36,1 | 15,1 | 1036 |
| **V_drop** (notre méthode : carte de QP, flux RoI) | émetteur | 28,1 | 37,8 | 4,7 | 358 |
| **V_drop + cache de la RoI** (notre amélioration) | émetteur + vecteurs du flux | 28,2 | 37,8 | 3,0 | 282 |
| DynamicViT (rho = 0,7), flux uniforme | récepteur, contenu | 29,3 | 32,8 | 9,5 | 697 |
| CodecSight (vecteurs, réutilisation) | récepteur, vecteurs + mémoire | 32,3 | 35,6 | 12,9 | 904 |
| Arena (boucle fermée, réutilisation) | émetteur, retour du récepteur | 31,7 | 35,9 | 4,6 | 342 |

Pour Arena, le tableau donne la variante au seuil F en RVB 0-1. La variante F en 0-255 est dans `compare_equal_bitrate.csv`.

Notre méthode perd les têtes que l'émetteur ne voit pas : c'est la colonne « toutes les têtes ». Sur les têtes protégées, elle est la plus précise. Avec le cache de la RoI, elle a aussi l'énergie la plus basse ; sans le cache, Arena (F en RVB 0-1) consomme un peu moins (342 contre 358 mJ), mais il lui faut une voie de retour du récepteur vers la caméra.

Le cache de la RoI réduit encore l'énergie de 21 % sur les films, sans perte de précision. Sur les vidéos Xiph (`xiph_cache/`, script `partanen/scripts/vit_xiph_cache.py`), la baisse est de 47 %, à précision égale en moyenne sur les 21 cas (7 vidéos x QP 32, 37, 42).

Arena et CodecSight n'ont pas de code public. Leurs règles sont réimplémentées d'après les articles, et les écarts sont décrits en tête de `colab/4_comparaisons/vcm_vit_baselines.py`.

Le DynamicViT retenu est celui de `dynamic_final/` (taux du dos choisi sur la validation : `dynamic_search/choix.txt`). Les essais abandonnés en cours de route (autres réglages de DynamicViT, variantes de notre récepteur avec image clé ou mémoire) ne sont pas dans le dépôt.

Refaire le tableau et les figures :

```bash
.venv/bin/python colab/4_comparaisons/vcm_vit_compare.py
.venv/bin/python colab/4_comparaisons/vcm_vit_paper_figures.py
```

Le premier script refait `compare_equal_bitrate.csv` (tableau 7 de l'article) et les figures en français. Le second écrit les deux figures de l'article, en anglais, dans `paper_figures/` : `compare_ap_vs_bitrate.png` (figure 13) et `compare_ap_vs_energy.png` (figure 14). Le tableau 8 de l'article (cache de la RoI sur Xiph) vient de `xiph_cache/accuracy_tau8_R16.csv` et `xiph_cache/energy_tau8_R16_qp37.csv`.

## Limites connues du code

- L'énergie est celle du boîtier du processeur (RAPL) sur une seule machine ; la mémoire et le disque ne sont pas comptés.
- Les vecteurs de mouvement du récepteur sont lus dans le fichier écrit par l'encodeur : FFmpeg ne les exporte pas pour le HEVC. Ce sont les mêmes que ceux qu'un décodeur reconstruit en lisant le flux.
