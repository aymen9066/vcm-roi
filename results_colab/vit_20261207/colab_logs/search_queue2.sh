#!/bin/bash
cd /content/vcm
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
    f"taux du dos, D_rho07, 4 époques : validation (meilleur AP) {res} -> choisi {best} ; poids de ratio : 2 (défaut du papier, non cherché)\n")
print(best)
EOF
)
PLR=$(python -c "print(10*$BB)")
echo "$(date) taux du dos choisi $BB"
for c in D_rho07 D_match; do
  python vcm_vit_dynamic.py train --cfg $c --epochs 10 --lr $PLR --bb-mult 0.1 --freeze 0 --ratio-w 2 --patience 3 \
      --tag $c --out dynamic_final > /content/final_$c.log 2>&1
  python vcm_vit_dynamic.py eval --cfg $c --tag $c --out dynamic_final > /content/final_eval_$c.log 2>&1
  echo "$(date) $c complet évalué"
done
echo "$(date) FILE TERMINÉE"
