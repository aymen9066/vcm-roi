#!/bin/bash
SRC=/content/drive/MyDrive/vcm_roi_colab/vcm_vit_baselines.py
(
  until grep -q DONE /content/baselines.log; do sleep 20; done
  until grep -q rgb01 $SRC; do sleep 10; done
  cp $SRC /content/vcm/ && cd /content/vcm
  echo "$(date) variantes : début"
  python vcm_vit_baselines.py codecsight > /content/baselines2.log 2>&1 && \
  python vcm_vit_baselines.py arena_rgb01 >> /content/baselines2.log 2>&1 && \
  python vcm_vit_baselines.py eval >> /content/baselines2.log 2>&1
  echo DONE >> /content/baselines2.log; echo "$(date) variantes : fin"
) &
(
  until grep -q DONE /content/dyn_D_rho07.log; do sleep 30; done
  cd /content/vcm; echo "$(date) D_match : début"
  python vcm_vit_dynamic.py train --cfg D_match --epochs 10 > /content/dyn_D_match.log 2>&1 && \
  python vcm_vit_dynamic.py eval --cfg D_match > /content/dyn_eval_D_match.log 2>&1
  echo DONE >> /content/dyn_D_match.log; echo "$(date) D_match : fin"
) &
wait
