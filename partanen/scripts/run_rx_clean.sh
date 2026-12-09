#!/usr/bin/env bash
# =====================================================================================================================
# Fichier : partanen/scripts/run_rx_clean.sh — remesure propre des coûts du récepteur (environ 45 min)
# =====================================================================================================================
# Pourquoi : mesurer les coûts unitaires du récepteur et des boucles complètes (pour vérifier que la somme des étapes
# mesurées séparément est juste), et l'énergie des ViT sur le portable, turbo coupé.
#   Étape 1 : coûts unitaires du récepteur (YOLOv8n/s/m, INT8, entrée 320, recadrages, suivi, boucles complètes).
#   Étape 2 : énergie des ViT et des YOLOv8n (640, 320) sur les extraits HollywoodHeads, jetons vraiment retirés.
# Avant : sudo chmod -R a+r /sys/class/powercap/intel-rapl*  ;  echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
# Lancer : partanen/scripts/run_rx_clean.sh
# Résultats : étape 1 dans results_partanen/6_vcm/<date_heure>_rx_clean/rx_clean/receiver_energy.csv ;
#             étape 2 dans results_colab/vit_20261122/laptop_energy/<date_heure>/energy.csv (dossier daté, rien n est écrasé)
# =====================================================================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
fail() { echo "ARRÊT : $1" >&2; exit 1; }
cat /sys/class/powercap/intel-rapl:0/energy_uj > /dev/null 2>&1 || fail "RAPL illisible : sudo chmod -R a+r /sys/class/powercap/intel-rapl*"
grep -q Discharging /sys/class/power_supply/*/status 2>/dev/null && fail "Sur batterie : brancher le chargeur"
[ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null)" = "1" ] || fail "Turbo actif : echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo"
FREE_GB=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$FREE_GB" -ge 4 ] || fail "Seulement $FREE_GB Go de mémoire libre (4 Go au moins)"
STAMP=$(date +%Y%m%d_%H%M%S)_rx_clean${RX_TAG:-}  # RX_TAG=_kde quand le bureau est ouvert
export VCM_RESULTS=$PWD/results_partanen/6_vcm/$STAMP
mkdir -p "$VCM_RESULTS"
LOG=$VCM_RESULTS/run.log
{ echo "début : $(date '+%F %T')"; echo "turbo coupé : $(cat /sys/devices/system/cpu/intel_pstate/no_turbo)";
  echo "charge : $(cut -d' ' -f1-3 /proc/loadavg)"; echo "mémoire libre : $FREE_GB Go"; } > "$VCM_RESULTS/environment.txt"
echo "=== ÉTAPE 1 — coûts unitaires du récepteur — $(date '+%T') ===" | tee -a "$LOG"
$PY partanen/scripts/receiver_energy.py configs/rx_clean.yaml 2>&1 | tee -a "$LOG"
echo "=== ÉTAPE 2 — énergie des ViT et des YOLOv8n (HollywoodHeads, laptop) — $(date '+%T') ===" | tee -a "$LOG"
systemd-run --user --scope -q -p MemoryMax=2G -p MemorySwapMax=0 $PY colab/3_vit_jetons_roi/vcm_vit_energy.py --rounds 10 --block 40 2>&1 | tee -a "$LOG"
echo "=== FIN — $(date '+%T') ===" | tee -a "$LOG"
echo "fin : $(date '+%F %T')" >> "$VCM_RESULTS/environment.txt"
