#!/usr/bin/env bash

# Schedules are keyed by the paper-style retained-token setting.
# Layer numbers are 0-indexed in code.  The first pruning stage is fixed at
# layer=2.  Later pruning layers are mapped from the SparseVLM 32-layer
# reference layers (2,6,15) by total decoder depth.  Stage-2/final token
# targets follow the SparseVLM table; stage-1 is adjusted to match the average
# keep setting under the SparseVLM layer-counting convention.
#
# LLaVA-OneVision entries below are absolute counts for a 729-token reference
# image.  At runtime the decoder scales them by n_img/729 (AnyRes ratio mode).
sparsevlm_prune_schedule() {
  local backbone="$1"
  local keep="$2"

  case "${backbone}:${keep}" in
    qwen25_vl:256) echo "2:506,5:189,13:103" ;;
    qwen25_vl:384) echo "2:1273,5:189,13:189" ;;
#    qwen25_vl:512) echo "2:1287,5:343,13:343" ;;
    qwen25_vl:1296) echo "2:1296,5:1296,13:1296" ;;
#    qwen25_vl:384) echo "2:624,5:426,13:192" ;;
#    qwen25_vl:512) echo "2:868,5:580,13:300" ;;
#    qwen25_vl:384) echo "2:594,5:381,13:222" ;;
#    qwen25_vl:512) echo "2:773,5:533,13:344" ;;

#    llava_onevision:146) echo "2:88,7:86,17:60" ;;
#    llava_onevision:219) echo "2:179,7:177,17:128" ;;
#    llava_onevision:292) echo "2:270,7:270,17:194" ;;
#    llava_onevision:146) echo "2:283,5:110,13:60" ;;
    llava_onevision:146) echo "2:400,5:100,13:42" ;;
#    llava_onevision:146) echo "2:500,5:85,13:30" ;;
#    llava_onevision:146) echo "2:600,5:70,13:18" ;;
#    llava_onevision:146) echo "2:250,5:115,13:64" ;;
    llava_onevision:219) echo "2:334,5:219,13:128" ;;
    llava_onevision:292) echo "2:439,5:304,13:198" ;;
    llava_onevision:729) echo "2:729,5:729,13:729" ;;

    # LLaVA-1.6 34B (Yi-34B, 60 layers -> prune layers 2,11,28; 1176 reference
    # vision tokens per SparseVLM+ Table 3).  Stage-2/3 targets come from the
    # 576-token LLaVA-1.5 reference table interpolated at the 576-equivalent
    # keep level and scaled by 1176/576; stage-1 is solved so the layer-weighted
    # average keep over 60 layers matches the keep setting.  Targets are scaled
    # by n_img/1176 at runtime (AnyRes unpadding makes n_img vary slightly).
    llava_16:384) echo "2:717,11:397,28:234" ;;
    llava_16:256) echo "2:629,11:212,28:117" ;;
    llava_16:128) echo "2:321,11:68,28:40" ;;
    llava_16:1176) echo "2:1176,11:1176,28:1176" ;;

    convllava:64)  echo "2:63,6:34,15:20" ;;
    convllava:96) echo "2:240,6:54,15:28" ;;
    convllava:128) echo "2:238,6:108,15:60" ;;
    convllava:192) echo "2:297,6:200,15:118" ;;
    convllava:576) echo "2:576,6:576,15:576" ;;

    cambrian:64) echo "2:102,8:34,19:20" ;;
    cambrian:96) echo "2:251,8:54,19:28" ;;
    cambrian:128) echo "2:253,8:108,19:60" ;;
    cambrian:192) echo "2:308,8:200,19:118" ;;

    *)
      echo "[suite][ERROR] no SparseVLM+ prune schedule for backbone=${backbone} keep=${keep}" >&2
      return 1
      ;;
  esac
}
