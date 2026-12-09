# Code exécuté sur Google Colab (GPU)

Ce dossier contient les expériences qui demandent un GPU : la préparation des modèles, puis trois tests du récepteur. Les mesures d'énergie se font ensuite sur le portable, avec le compteur RAPL, comme pour le reste du projet.

Les dossiers sont numérotés dans l'ordre où les expériences ont été faites. Chaque script commence par un en-tête qui explique ce qu'il fait, ses entrées, ses sorties et la commande pour le lancer.

| Dossier | Expérience | Date, GPU | Résultats |
|---|---|---|---|
| `1_preparation/` | Têtes de référence des vidéos Xiph, notre YOLOv8s de têtes, réseau de suivi réappris sur les vecteurs de notre Kvazaar | nov. 2026 | `data/xiph_well_known/heads/`, `tools/head_detector/`, `results_partanen/weights/` |
| `2_yolo_carte_qp/` | Test CNN : un YOLOv8n qui lit la carte de QP en 4e canal sert-il mieux que le même YOLO sans la carte ? | 21/11, L4 | `results_colab/qp_yolo_20261121/` |
| `3_vit_jetons_roi/` | Test ViT : un YOLOS-Tiny qui ne calcule que les jetons de la RoI (lue dans la carte de QP) | 22/11 | `results_colab/vit_20261122/` |
| `4_comparaisons/` | Comparaison avec DynamicViT, Arena et CodecSight, et notre amélioration (cache de la RoI) | 7-8/12, L4 | `results_colab/vit_20261207/` |
| `vcm_roi_experiments.ipynb` | Le carnet Colab qui enchaîne toutes ces étapes, cellule par cellule, avec une explication avant chaque bloc | | |

## 1. Préparation (`1_preparation/`)

| Script | Rôle |
|---|---|
| `head_detect.py` | Détections brutes de têtes (YOLOv8m, image et miroir) sur les 5 vidéos Xiph. Elles sont ensuite nettoyées par `partanen/clean_heads.py`. |
| `head_train.py` | Entraîne notre YOLOv8s de têtes sur SCUT-HEAD A+B avec la recette Ultralytics par défaut. C'est le modèle de tâche intermédiaire entre nano et medium. |
| `tracker_retrain.py` | Réapprend le réseau de suivi de Partanen sur les vecteurs de notre Kvazaar (vidéos a1 à a47), puis le teste sur a48 à a85. Il tourne à côté des fichiers de `partanen/` (`tracker.py`, `fetch_dataset.py`, le correctif de Kvazaar). |

## 2. YOLO qui lit la carte de QP (`2_yolo_carte_qp/`)

Ordre : `vcm_qp_prep.py` (extraits HollywoodHeads, encodage uniforme et RoI, images) → `vcm_qp_train.py` → `vcm_qp_eval.py` → `vcm_qp_split.py` (têtes dans et hors de la RoI) → `vcm_qp_figures.py` (sur le portable).

Résultat : la carte de QP n'apporte rien (D = E à 0,7 AP près). Affiner sur les images RoI fait moins bien qu'affiner sur les images uniformes. Le gain du VCM se voit sur les têtes que l'émetteur a protégées.

## 3. ViT à jetons RoI (`3_vit_jetons_roi/`)

Ordre : `vcm_vit_images.py` (images décodées) → `vcm_vit_tokens.py train` puis `eval` (V_full, V_drop, V_mix) → `vcm_vit_energy.py` (énergie sur le portable) → `vcm_vit_figures.py`.

`vcm_vit_tokens.py` définit aussi le modèle, le masque des jetons et le calcul des GFLOPs. Les autres scripts l'importent, ainsi que `score` de `2_yolo_carte_qp/vcm_qp_split.py`.

## 4. Comparaisons (`4_comparaisons/`)

Les comparaisons utilisent les mêmes 120 extraits de test, le même balayage de QP et le même modèle de départ que notre méthode. Tous les réglages sont choisis sur le film de validation, jamais sur le test.

| Script | Méthode |
|---|---|
| `vcm_vit_dynamic.py` | **DynamicViT** (Rao et al., NeurIPS 2021) : le prédicteur de jetons de leur code officiel (licence MIT), adapté à la détection. Il élague au récepteur, d'après le contenu, sur l'image entière. |
| `vcm_vit_baselines.py` | Règles de choix des jetons d'**Arena** (Peng et al., IEEE TC 2026) et de **CodecSight** (Zou et al., arXiv 2604.06036). Leur code n'est pas public : elles sont réimplémentées d'après les articles, et les écarts sont dits dans l'en-tête. |
| `vcm_vit_reuse.py` | Les mêmes règles avec réutilisation des jetons sautés, comme dans leurs systèmes. Arena tourne en boucle fermée : ce sont les versions du tableau final. |
| `vcm_vit_cache.py` | **Notre amélioration**, V_drop + cache de la RoI : on ne recalcule que les jetons de la RoI qui ont bougé d'après les vecteurs du flux, avec un rafraîchissement toutes les 16 images. Pas de réentraînement. La même règle sur les vidéos Xiph (précision et énergie sur le portable) : `partanen/scripts/vit_xiph_cache.py`. |
| `vcm_vit_energy_baselines.py` | Énergie de chaque méthode sur le portable (RAPL, jetons vraiment retirés). |
| `vcm_vit_compare.py` | Tableau à débit égal et figures (`results_colab/vit_20261207/compare_*`). |

## Lancer les scripts

**Sur Colab :** le carnet copie les scripts **à plat** dans `/content/vcm`, sans sous-dossiers, et ils s'importent entre eux depuis là. Les chemins Drive (`/content/drive/MyDrive/vcm_roi_colab/...`) sont en tête de chaque script.

**Sur le portable :** les scripts d'énergie et de figures se lancent depuis la racine du dépôt. Les scripts trouvent seuls leurs voisins des autres sous-dossiers.

```bash
.venv/bin/python colab/4_comparaisons/vcm_vit_compare.py
```
