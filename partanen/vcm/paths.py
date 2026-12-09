# Fichier : partanen/vcm/paths.py
# Emplacements communs à la chaîne VCM de Partanen.
import os

PARTANEN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.path.dirname(PARTANEN)
XIPH_DIR = os.path.join(PROJECT, "data", "xiph_well_known")
CLIPS_DIR = os.path.join(XIPH_DIR, "clips")  # vidéos converties à chaque résolution, une fois pour toutes
HEADS_CSV = os.path.join(XIPH_DIR, "heads", "heads_clean.csv")
# run_night3.sh choisit un dossier daté par exécution, pour que les essais ne s'écrasent pas
RESULTS_DIR = os.environ.get("VCM_RESULTS", os.path.join(PROJECT, "results_partanen", "6_vcm"))
KVAZAAR = os.path.join(PROJECT, "tools", "kvazaar_install", "bin", "kvazaar")
WEIGHTS_DIR = os.path.join(PROJECT, "results_partanen", "weights")
# Poids du suiveur : "authors" = appris sur les vecteurs des auteurs (réplication) ; "kvz_*" = réappris sur Colab avec
# les vecteurs de notre Kvazaar sur a1 à a47 (colab/1_preparation/tracker_retrain.py), à QP 37 seul ou à tous les QP de l'expérience.
TRACKER_WEIGHTS = {"authors": os.path.join(WEIGHTS_DIR, "tracker_seed{}.pt"),
                   "kvz_qp37": os.path.join(WEIGHTS_DIR, "tracker_kvz_qp37_seed{}.pt"),
                   "kvz_allqp": os.path.join(WEIGHTS_DIR, "tracker_kvz_allqp_seed{}.pt")}
# Détecteurs de têtes YOLOv8 entraînés sur SCUT-HEAD A+B (Abcfsa/YOLOv8_head_detector, version ONNX de trysem, MIT).
# Même source et même entraînement pour les deux tailles : seule la taille du réseau change entre eux.
HEAD_DIR = os.path.join(PROJECT, "tools", "head_detector")
# head_s : YOLOv8s entraîné par nous sur Colab (colab/1_preparation/head_train.py), recette Ultralytics par défaut, même jeu A+B ;
# sa recette diffère donc de celle, non publiée, des deux autres.
TASK_MODELS = {"head_n": os.path.join(HEAD_DIR, "yolo-head-nano.onnx"),
               "head_s": os.path.join(HEAD_DIR, "yolo-head-small.onnx"),
               "head_m": os.path.join(HEAD_DIR, "yolo-head-medium.onnx")}
# Variantes pour la réduction de la tâche (run 2) : INT8 (NNCF, calibré sur des images SFU, jamais sur les vidéos de
# test) et head_s à entrée réduite, exporté depuis ses poids (320 pour l'image entière, 160 pour les recadrages).
INT8_DIR = os.path.join(HEAD_DIR, "int8")
TASK_VARIANTS = {f"{m}_int8": os.path.join(INT8_DIR, f"{m}.xml") for m in TASK_MODELS} | {
    "head_s_320": os.path.join(HEAD_DIR, "yolo-head-small-320.onnx"),
    "head_s_160": os.path.join(HEAD_DIR, "yolo-head-small-160.onnx")}
HEAD_S_WEIGHTS = os.path.join(HEAD_DIR, "yolo-head-small.pt")
ROI_MODEL = TASK_MODELS["head_n"]  # comme le papier : un YOLOv8n de têtes côté émetteur
