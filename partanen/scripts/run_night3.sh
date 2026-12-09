#!/usr/bin/env bash
# =====================================================================================================================
# Fichier : partanen/scripts/run_night3.sh — NUIT 3 (nuit finale, détection de têtes)
# =====================================================================================================================
# Ce que fait ce script, en une phrase : il mesure, sur les vidéos Xiph et à trois résolutions, tout ce que coûte et
# rapporte le codage RoI par rapport au codage uniforme (débit, énergie de chaque étape, précision, mesures machine à
# machine), puis fabrique les tableaux, les figures et les vidéos.
#
# AVANT DE LANCER (les droits RAPL reviennent à chaque redémarrage) :
#     sudo chmod -R a+r /sys/class/powercap/intel-rapl*               # lire le compteur d'énergie du processeur
#     echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo   # turbo coupé : mesures stables et comparables
#     chargeur branché, applications lourdes fermées
# LANCER :          partanen/scripts/run_night3.sh
# REPRENDRE :       partanen/scripts/run_night3.sh <date_heure>   (continue dans le même dossier, sans refaire le fait)
# ESSAI RAPIDE :    CONFIG=night3_smoke partanen/scripts/run_night3.sh   (une vidéo 360p de 32 images, ~10 min)
#
# Les réglages (vidéos, QP, émetteurs, modèles) sont dans partanen/configs/night3.yaml et night3_bg.yaml.
# Tous les résultats vont dans results_partanen/6_vcm/<date_heure>/ ; un dossier n'est jamais réécrit.
# Une étape en échec n'arrête pas les suivantes (personne ne surveille la nuit) ; le compte est donné à la fin.
# =====================================================================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
S=partanen/scripts
CONFIG=${CONFIG:-night3}
BG=${CONFIG/night3/night3_bg}        # night3 -> night3_bg, night3_smoke -> night3_bg_smoke
STAMP=${1:-$(date +%Y%m%d_%H%M%S)}
CAP="systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0"   # plafond mémoire pour les étapes PyTorch

# ---------------------------------------------------------------------------------------------------------------------
# 0. VÉRIFICATIONS : une erreur ici évite une nuit perdue. Le script refuse de partir si une condition manque.
# ---------------------------------------------------------------------------------------------------------------------
fail() { echo "ARRÊT : $1" >&2; exit 1; }
cat /sys/class/powercap/intel-rapl:0/energy_uj > /dev/null 2>&1 || fail "RAPL illisible : sudo chmod -R a+r /sys/class/powercap/intel-rapl*"
grep -q Discharging /sys/class/power_supply/*/status 2>/dev/null && fail "Sur batterie : brancher le chargeur"
[ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null)" = "1" ] || fail "Turbo actif : echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo"
FREE_GB=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$FREE_GB" -ge 4 ] || fail "Seulement $FREE_GB Go de mémoire libre (4 Go au moins) : fermer des applications"
DISK_GB=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
[ "$DISK_GB" -ge 20 ] || fail "Seulement $DISK_GB Go de disque libre (20 Go au moins)"
LOAD=$(cut -d' ' -f1 /proc/loadavg)
awk "BEGIN {exit !($LOAD > 1.5)}" && echo "Attention : charge $LOAD, d'autres programmes tournent (énergie plus bruitée). Ctrl+C dans 20 s pour annuler." && sleep 20

export VCM_RESULTS=$PWD/results_partanen/6_vcm/$STAMP   # lu par le code Python (vcm/paths.py) : où écrire
mkdir -p "$VCM_RESULTS"
LOG=$VCM_RESULTS/run.log
FAILED=0
STEP=0

# step "titre" "explication" commande... : affiche un bandeau numéroté dans le terminal et run.log, lance la commande,
# compte les échecs.
step() {
    STEP=$((STEP + 1))
    local title=$1 why=$2
    shift 2
    { echo
      echo "=== ÉTAPE $STEP — $title — $(date '+%F %T') ==="
      echo "    $why"
      echo "    commande : $*"; } | tee -a "$LOG"
    "$@" 2>&1 | tee -a "$LOG"
    if [ "${PIPESTATUS[0]}" -ne 0 ]; then
        echo "ÉCHEC de l'étape $STEP : $title" | tee -a "$LOG"
        FAILED=$((FAILED + 1))
    fi
}

# Journal des processus les plus actifs toutes les 5 min, en arrière-plan (une nuit précédente : un processus inconnu a doublé la
# puissance de repos ; ce journal permet de le retrouver). Arrêté automatiquement à la fin du script.
( while true; do
    { echo "--- $(date '+%F %T') charge $(cut -d' ' -f1-3 /proc/loadavg), mémoire libre $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) Mo"
      top -b -n1 -o %CPU -w 160 | sed -n 8,15p; } >> "$VCM_RESULTS/processes.log"
    sleep 300
  done ) &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null' EXIT

# Conditions de la mesure (reproductibilité) : processeur, turbo, alimentation, versions, empreintes des modèles
{
    echo "début : $(date '+%F %T')"
    echo "configuration : $CONFIG + $BG"
    grep -m1 'model name' /proc/cpuinfo
    uname -sr
    echo "turbo coupé (no_turbo) : $(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
    echo "gouverneur : $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    echo "profil : $(cat /sys/firmware/acpi/platform_profile 2>/dev/null)"
    echo "alimentation : $(cat /sys/class/power_supply/*/status 2>/dev/null | tr '\n' ' ')"
    echo "limite longue RAPL (W) : $(( $(cat /sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw) / 1000000 ))"
    echo "mémoire libre au départ : $FREE_GB Go, charge : $LOAD"
    ffmpeg -version | head -1
    tools/kvazaar_install/bin/kvazaar --version | head -1
    $PY -c "import torch, openvino; print('torch', torch.__version__, 'openvino', openvino.__version__)" 2>/dev/null
    sha256sum tools/head_detector/*.onnx results_colab/vit_20261122/weights/*/best.pt
} > "$VCM_RESULTS/environment.txt"
cp "partanen/configs/$CONFIG.yaml" "partanen/configs/$BG.yaml" "$VCM_RESULTS/"

# ---------------------------------------------------------------------------------------------------------------------
# 1 à 5 : MESURES. L'énergie passe en premier, quand la machine est la plus calme.
# ---------------------------------------------------------------------------------------------------------------------
step "Tests" \
     "Vérifie les briques (carte de QP, encodeur, suiveur, mAP) avant de mesurer quoi que ce soit." \
     $PY partanen/tests/test_vcm.py

step "Énergie de l'émetteur et du décodage" \
     "Pour chaque vidéo et émetteur, à QP 32 et 37, 3 répétitions : énergie RAPL de chaque étape mesurée seule (trouver la RoI, carte de QP, encodage, décodage, tâche, suivi), repos avant/après, puissance de repos soustraite. -> energy.csv" \
     $PY $S/run_experiment.py "configs/$CONFIG.yaml" energy

step "Précision et machine à machine" \
     "Pour chaque vidéo, émetteur et QP (27 à 47) : débit, mAP des 3 modèles de tâche, PSNR/SSIM, fidélité et écart de caractéristiques, tâche 1 image sur 8 ou 16 ; mêmes mesures image par image dans frames/. Les flux sont gardés. -> quality.csv, frames/, streams/" \
     $PY $S/run_experiment.py "configs/$CONFIG.yaml" quality

step "Variante fond +16" \
     "Même passe de précision avec le fond à QP de base + 16 au lieu de + 12 (QP 32 à 42) : le fond à + 12 coûte-t-il des bits pour rien ? -> ${BG}/quality.csv" \
     $PY $S/run_experiment.py "configs/$BG.yaml" quality

step "Données de toutes les images" \
     "QP 37 et 42 : détections des 3 modèles sur les 240 images de chaque flux, vecteurs de mouvement, détections de l'émetteur avec leur score ; pour simuler ensuite un récepteur adaptatif et d'autres seuils d'émetteur. -> collect/" \
     $PY $S/collect_receiver.py "configs/$CONFIG.yaml"

# ---------------------------------------------------------------------------------------------------------------------
# 6 à 8 : SYNTHÈSE à partir des mesures (aucune nouvelle mesure d'énergie).
# ---------------------------------------------------------------------------------------------------------------------
step "Tableaux de synthèse" \
     "Énergie nette moyenne, BD-rate, écarts de débit, machine à machine, suivi récepteur. -> summary/, REPORT.md" \
     $PY $S/summarize.py "$CONFIG"

step "Figures générales" \
     "Figures de la chaîne (énergie par étape, Pareto énergie/précision, suivi récepteur). -> figures/" \
     $PY $S/make_figures.py "$CONFIG"

step "Vidéos" \
     "Chaque flux en MP4 sans réencodage, et la carte de qualité (vert = protégé, rouge = fond dégradé) en vidéo au QP 37. -> videos/, quality_maps/" \
     $PY $S/export_outputs.py "$CONFIG"

# ---------------------------------------------------------------------------------------------------------------------
# 9 et 10 : ViT (PyTorch, plafond mémoire de 2 Go : un chargement trop gros a bloqué le portable le 22/11).
# ---------------------------------------------------------------------------------------------------------------------
step "ViT sur Xiph : précision" \
     "Les ViT entraînés sur HollywoodHeads (normal, et jetons RoI seulement) sur les flux de la nuit, tous les QP ; AP toutes les têtes / dans la RoI / hors RoI. -> vit_xiph.csv" \
     $CAP $PY $S/vit_xiph.py "configs/$CONFIG.yaml"

step "ViT sur Xiph : énergie" \
     "Énergie RAPL du ViT normal (flux uniforme) et du ViT à jetons RoI (flux RoI), QP 37, une image à la fois, jetons vraiment retirés. -> vit_xiph_energy.csv" \
     $CAP $PY $S/vit_xiph.py "configs/$CONFIG.yaml" --energy

# ---------------------------------------------------------------------------------------------------------------------
# 11 à 15 : FIGURES DE LA NUIT 3, ÉNERGIE DE TRANSMISSION (calcul, pas une mesure) et DONNÉES LISIBLES.
# ---------------------------------------------------------------------------------------------------------------------
step "Figures de la nuit 3" \
     "9 figures et leurs tableaux : précision/débit, écart RoI - uniforme (même QP et débit égal), énergie par étape, machine à machine, variantes d'émetteur, ViT, suivi récepteur, PSNR/SSIM. -> night3_figures/" \
     $PY $S/night3_figures.py "$VCM_RESULTS" "$CONFIG"

step "Énergie totale par modèle et par K" \
     "Énergie mesurée de toute la chaîne (sans transmission), par modèle de tâche et K = 1, 8, 16, uniforme contre RoI, avec le mAP : même QP (moyenne des vidéos, puis 1080p) et débit à peu près égal (RoI QP 32 contre uniforme QP 37, 1080p). -> night3_figures/10_total_energy_*" \
     bash -c "$PY $S/night3_total_energy.py '$VCM_RESULTS' '$CONFIG' && $PY $S/night3_total_energy.py '$VCM_RESULTS' '$CONFIG' --resolution 1080p && $PY $S/night3_total_energy.py '$VCM_RESULTS' '$CONFIG' --resolution 1080p --pair --qp 32"

step "Énergie de transmission simulée" \
     "Ajoute à l'énergie mesurée un coût marginal par bit envoyé (balayé de 1 nJ à 25 µJ par bit ; repères Wi-Fi 6, 5G, 4G, LoRa) et calcule le seuil où la RoI devient rentable. -> night3_figures/transmission_*" \
     $PY $S/transmission_model.py "$VCM_RESULTS/$CONFIG" "$VCM_RESULTS/$CONFIG/night3_figures"

step "Figures complémentaires" \
     "Énergie de l'émetteur par résolution, comparaison des façons de suivre au récepteur (rejouée sur les détections de collect/), modèles à bande passante égale ; et le ViT sur HollywoodHeads (précision Colab, énergie portable). -> night3_figures/11_* à 13_*, vit_hh_*" \
     bash -c "$PY $S/night3_extra_figures.py '$VCM_RESULTS' '$CONFIG' && $PY colab/3_vit_jetons_roi/vcm_vit_figures.py results_colab/vit_20261122 '$VCM_RESULTS/$CONFIG/night3_figures'"

step "Données lisibles" \
     "Tableaux CSV au format long avec noms clairs (énergie par étape et totale, précision, qualité d'image, ViT, suivi, transmission) et copie des fichiers bruts. -> data/" \
     $PY $S/export_professor_data.py "$VCM_RESULTS" "$VCM_RESULTS/data" "$CONFIG"

echo | tee -a "$LOG"
echo "=== $(date '+%F %T') FIN : $STEP étapes, $FAILED en échec ===" | tee -a "$LOG"
echo "fin : $(date '+%F %T')" >> "$VCM_RESULTS/environment.txt"
exit "$FAILED"
