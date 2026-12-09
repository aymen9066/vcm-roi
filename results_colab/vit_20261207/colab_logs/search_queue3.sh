#!/bin/bash
cd /content/vcm
S=/content/drive/MyDrive/vcm_roi_colab/vit
while pgrep -f "tag rho07_bb1e-4" > /dev/null; do sleep 30; done
echo "$(date) rho07_bb1e-4 fini"
BB=$(python - <<'EOF'
import re, glob, os
res = {}
for f in glob.glob("/content/drive/MyDrive/vcm_roi_colab/vit/dynamic_search/rho07_bb*/log.txt"):
    aps = [float(m) for m in re.findall(r"val \(np.float64\(([0-9.]+)\)", open(f).read())]
    if aps: res[os.path.basename(os.path.dirname(f))[len("rho07_bb"):]] = max(aps)
best = max(res, key=res.get)
open("/content/drive/MyDrive/vcm_roi_colab/vit/dynamic_search/choix.txt", "a").write(
    f"taux du dos, D_rho07, 4 époques : validation (meilleur AP) {res} -> choisi {best}\n")
print(best)
EOF
)
PLR=$(python -c "print(10*$BB)")
echo "$(date) taux du dos choisi $BB"
full() {  # cfg ratio tag
  python vcm_vit_dynamic.py train --cfg $1 --epochs 10 --lr $PLR --bb-mult 0.1 --freeze 0 --ratio-w $2 --patience 3 \
      --tag $3 --out dynamic_final > /content/final_$3.log 2>&1
  echo "$(date) $3 entraîné"
}
full D_rho07 2 D_rho07
python vcm_vit_dynamic.py eval --cfg D_rho07 --tag D_rho07 --out dynamic_final > /content/final_eval_D_rho07.log 2>&1
echo "$(date) D_rho07 évalué"
full D_match 2 D_match_rw2
full D_match 5 D_match_rw5
RW=$(python - <<'EOF'
import re
res = {}
for rw in ("2", "5"):
    t = open(f"/content/drive/MyDrive/vcm_roi_colab/vit/dynamic_final/D_match_rw{rw}/log.txt").read()
    res[rw] = max(float(m) for m in re.findall(r"val \(np.float64\(([0-9.]+)\)", t))
best = max(res, key=res.get)
open("/content/drive/MyDrive/vcm_roi_colab/vit/dynamic_search/choix.txt", "a").write(
    f"poids de ratio, D_match, runs complets : validation (meilleur AP) {res} -> choisi {best}\n")
print(best)
EOF
)
echo "$(date) poids de ratio choisi pour D_match : $RW"
python vcm_vit_dynamic.py eval --cfg D_match --tag D_match_rw$RW --out dynamic_final > /content/final_eval_D_match.log 2>&1
cp $S/dynamic_final/eval_D_match_rw$RW.csv $S/dynamic_final/eval_D_match.csv
echo "$(date) FILE TERMINÉE"
