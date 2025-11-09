#!/bin/sh
# Quantization for WHITE vs DARK CHOCOLATE model (MAX78000)

# 1. UPDATE THIS variable to your recent log folder:
LOG_DIRECTORY="../ai8x-training/logs/2025.11.08-233353"

# 2. Run quantization using the best trained checkpoint
python quantize.py \
  $LOG_DIRECTORY/qat_best.pth.tar \
  $LOG_DIRECTORY/qat_best-quantized.pth.tar \
  --device MAX78000 -v "$@"

# --------------------------------------------------------------------
# Reference examples (keep commented)
# python quantize.py ../ai8x-training/logs/<old_run>/best.pth.tar \
#   ../ai8x-training/logs/<old_run>/qat_best-quantized.pth.tar \
#   --device MAX78000 -v "$@"
