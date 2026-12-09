#!/bin/bash
cd /content/vcm
S=/content/drive/MyDrive/vcm_roi_colab/vit/dynamic_search
until grep -q DONE /content/mem.log; do sleep 30; done
cp /content/drive/MyDrive/vcm_roi_colab/vcm_vit_dynamic.py /content/vcm/
best_of() {  # meilleur AP de validation de chaque run dont le dossier commence par $1 ; renvoie le suffixe gagnant
python - "$1" <<'EOF'
import re, glob, os, sys
res = {}
for f in glob.glob(f"/content/drive/MyDrive/vcm_roi_colab/vit/dynamic_search/{sys.argv[1]}*/log.txt"):
    aps = [float(m) for m in re.findall(r"val \(np.float64\(([0-9.]+)\)", open(f).read())]
    if aps: res[os.path.basename(os.path.dirname(f))[len(sys.argv[1]):]] = max(aps)
best = max(res, key=res.get)
with open("/content/drive/MyDrive/vcm_roi_colab/vit/dynamic_search/choix.txt", "a") as out:
    out.write(f"{sys.argv[1]} : validation (meilleur AP par réglage) {res} -> choisi {best}\n")
print(best)
EOF
}
short() {  # cfg plr ratio tag
  python vcm_vit_dynamic.py train --cfg $1 --epochs 4 --lr $2 --bb-mult 0.1 --freeze 0 --ratio-w $3 --patience 99 \
      --tag $4 --out dynamic_search > /content/$4.log 2>&1
  echo "$(date) $4 fini"
}
for bb in 1e-5 5e-5 1e-4; do short D_rho07 $(python -c "print(10*$bb)") 2 rho07_bb$bb; done
BB=$(best_of rho07_bb); PLR=$(python -c "print(10*$BB)")
echo "$(date) étape 1 : taux du dos choisi $BB"
for rw in 2 5; do short D_match $PLR $rw match_rw$rw; done
RW=$(best_of match_rw)
echo "$(date) étape 2 : poids de ratio choisi pour D_match $RW"
for c in "D_rho07 2" "D_match $RW"; do set -- $c
  python vcm_vit_dynamic.py train --cfg $1 --epochs 10 --lr $PLR --bb-mult 0.1 --freeze 0 --ratio-w $2 --patience 3 \
      --tag $1 --out dynamic_final > /content/final_$1.log 2>&1
  python vcm_vit_dynamic.py eval --cfg $1 --tag $1 --out dynamic_final > /content/final_eval_$1.log 2>&1
  echo "$(date) $1 complet évalué"
done
echo "$(date) FILE TERMINÉE"
