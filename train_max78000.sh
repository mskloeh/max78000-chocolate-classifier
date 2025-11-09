#!/bin/sh

# READ FIRST:
# This script is for the workshop-style setup. It contains multiple training setups.
# Uncomment ONLY the one you want to run.
#
# 1. Chocolate (white vs dark)  ← NEW
# 2. Cats vs Dogs               ← OLD
# 3. KWS
# 4. Face ID (temporary)
# 5. Emotion Recognition
#
# All of them assume you already activated the venv:
#   cd ai8x-training
#   source venv/Scripts/activate
# then:
#   source scripts/train_max78000.sh
#
# --------------------------------------------------------------------
# 1) TRAINING SCRIPT FOR WHITE vs DARK CHOCOLATE  (our current target)
# --------------------------------------------------------------------
python train.py \
  --epochs 5 \
  --optimizer Adam \
  --lr 0.001 \
  --wd 0 \
  --deterministic \
  --compress policies/schedule-catsdogs.yaml \
  --model ai85cdnet \
  --dataset chocolate_cls \
  --confusion \
  --param-hist \
  --embedding \
  --enable-tensorboard \
  --device MAX78000 "$@"

# --------------------------------------------------------------------
# 2) Training Script for Cats vs Dogs (keep for reference)
# --------------------------------------------------------------------
# python train.py --epochs 5 --optimizer Adam --lr 0.001 --wd 0 \
#   --deterministic \
#   --compress policies/schedule-catsdogs.yaml \
#   --model ai85cdnet \
#   --dataset cats_vs_dogs \
#   --confusion --param-hist --embedding \
#   --enable-tensorboard \
#   --device MAX78000 "$@"

# --------------------------------------------------------------------
# 3) Training Script for Key Word Spotting (KWS)
# --------------------------------------------------------------------
# python train.py --epochs 5 --optimizer Adam --lr 0.001 --wd 0 \
#   --deterministic \
#   --compress policies/schedule_kws20.yaml \
#   --model ai85kws20net \
#   --dataset KWS_20 \
#   --confusion \
#   --device MAX78000 "$@"

# --------------------------------------------------------------------
# 4) Training Script for Face ID (temporary)
# --------------------------------------------------------------------
# python train.py --epochs 5 --optimizer Adam --lr 0.001 --wd 0 \
#   --deterministic \
#   --compress policies/schedule-faceid.yaml \
#   --model ai85faceidnet \
#   --dataset FaceID \
#   --batch-size 100 \
#   --device MAX78000 \
#   --regression \
#   --print-freq 250 "$@"

# --------------------------------------------------------------------
# 5) Training Script for CIFAR Emotion Recognition
# --------------------------------------------------------------------
# python train.py --deterministic --epochs 5 --optimizer Adam --lr 0.001 --wd 0 \
#   --compress policies/schedule-cifar-nas.yaml \
#   --model ai85cifaremotionrecog \
#   --dataset emotion_recognition \
#   --device MAX78000 \
#   --batch-size 100 \
#   --print-freq 100 \
#   --validation-split 0 \
#   --use-bias \
#   --qat-policy policies/qat_policy_late_cifar.yaml \
#   --confusion "$@"

# Common template:
# python train.py --epochs <n> --optimizer Adam --lr 0.001 --wd 0 --deterministic \
#   --compress <schedule.yaml> --model <model> --dataset <dataset> \
#   --batch-size <bs> --confusion --device MAX78000 "$@"
