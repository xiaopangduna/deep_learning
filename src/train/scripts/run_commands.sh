#!/usr/bin/env bash
# 逐条执行下面的排队。只改「排队从这里往下改」以下的内容。
#
#   bash scripts/run_commands.sh
#
# 每个 step 是一段 shell，在单独的子 shell 里执行。脚本启动时位于仓库根。
# 要换目录就在这段里先 cd，这次 cd 不会带到下一个 step。
# 一段里的命令失败后，这一段停下，下一个 step 继续。
# 结束时列出成功和失败。Ctrl-C 停掉后续 step。
# 正文用单引号包住。注释掉一个 step 时，从 step 到结束引号的每一行都加上 #。

set -u

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || {
  echo "无法进入仓库根" >&2
  exit 1
}

ok=()
bad=()
step_n=0
interrupted=0

summary() {
  echo "========== 汇总 ==========" >&2
  echo "成功 (${#ok[@]}):" >&2
  if [[ ${#ok[@]} -eq 0 ]]; then
    echo "  (无)" >&2
  else
    local item
    for item in "${ok[@]}"; do
      echo "  - $item" >&2
    done
  fi
  echo >&2
  echo "失败 (${#bad[@]}):" >&2
  if [[ ${#bad[@]} -eq 0 ]]; then
    echo "  (无)" >&2
  else
    local item
    for item in "${bad[@]}"; do
      echo "  - $item" >&2
    done
  fi
}

finish() {
  local status=$?
  trap - EXIT
  summary
  if [[ $interrupted -eq 1 ]]; then
    exit 130
  fi
  if [[ ${#bad[@]} -gt 0 ]]; then
    exit 1
  fi
  exit "$status"
}

trap 'interrupted=1' INT
trap finish EXIT

step() {
  local body first rc
  step_n=$((step_n + 1))
  if [[ $# -eq 0 ]]; then
    echo "========== [$step_n] ==========" >&2
    echo "step 缺少命令" >&2
    bad+=("[$step_n] 缺少命令")
    return
  fi
  body=$1
  first=$(printf '%s\n' "$body" | sed -n '/[^[:space:]]/{p;q;}')

  echo "========== [$step_n] $(date '+%F %T') ==========" >&2
  printf '%s\n' "$body" >&2
  # 不用 || 接在子 shell 后面，否则子 shell 里的 set -e 不生效。
  (
    set -euo pipefail
    eval "$body"
  )
  rc=$?
  echo "[$step_n] exit=$rc" >&2
  echo >&2

  if [[ $interrupted -eq 1 ]]; then
    bad+=("[$step_n] $first (interrupted)")
    exit 130
  fi
  if [[ $rc -eq 0 ]]; then
    ok+=("[$step_n] $first")
  else
    bad+=("[$step_n] $first (exit $rc)")
  fi
}

echo "仓库根: $PWD" >&2
echo >&2

# ========== 排队从这里往下改 ==========
# CelebA test 多模型预标注对比（6 大类各自最强档位，按实测从快到慢排队）。
prelabel_csv=tmp/celeba/test/public_data__celeba_test__head.samples.csv
prelabel_refer=tmp/celeba/test/public_data__refer__head.csv
prelabel_out_dir=tmp/celeba/test

step "uv run python scripts/prelabel_yolo.py --csv ${prelabel_csv} --out ${prelabel_out_dir}/prelabel_yoloworld-l.csv --model yoloworld-l --classes head --conf 0.25 --batch 16 --device 0"
step "uv run python scripts/prelabel_yolo.py --csv ${prelabel_csv} --out ${prelabel_out_dir}/prelabel_yoloe-l.csv --model yoloe-l --classes head --conf 0.25 --batch 16 --device 0"
step "uv run python scripts/prelabel_yolo.py --csv ${prelabel_csv} --out ${prelabel_out_dir}/prelabel_yoloe-vp-l.csv --model yoloe-vp-l --classes head --refer-csv ${prelabel_refer} --conf 0.2 --batch 16 --device 0"
step "uv run python scripts/prelabel_yolo.py --csv ${prelabel_csv} --out ${prelabel_out_dir}/prelabel_florence2-large.csv --model florence2-large --classes head --batch 8 --device 0"
step "uv run python scripts/prelabel_yolo.py --csv ${prelabel_csv} --out ${prelabel_out_dir}/prelabel_gdino-base.csv --model gdino-base --classes head --conf 0.25 --batch 2 --device 0"
step "uv run python scripts/prelabel_yolo.py --csv ${prelabel_csv} --out ${prelabel_out_dir}/prelabel_owlv2-large.csv --model owlv2-large --classes head --conf 0.1 --batch 4 --device 0"

# 其他任务保留为示例，默认不执行。
# # --trainer.fast_dev_run true
# # 先从 ImageNet version_13 最后一次保存的训练状态恢复。
# imagenet_run=logs/image_classifiter_IMAGE_NET/version_13
# step "uv run python scripts/train.py fit --config ${imagenet_run}/config.yaml --ckpt_path ${imagenet_run}/checkpoints/last.ckpt"
#
# # 睁闭眼分类。按列表顺序串行执行，删去版本号即可跳过对应实验。
# eye_config_prefix=configs/experiments/image_classifiter/image_classifiter_from_detect_box_head_eye_open_mobilenet_v2
# for version in 0.1.1 0.1.2 0.1.3 0.1.4 0.1.5 0.1.6 0.1.7 0.1.8 0.1.9; do
#   step "uv run python scripts/train.py fit --config ${eye_config_prefix}_v${version}.yaml"
# done
# step '
# uv run scripts/train.py fit --config configs/experiments/face_attr_LFWA_14_mobilenet_v3.yaml
# '

# step '
# uv run python scripts/prelabel_yolo.py \
#   --csv tmp/celeba/image/train.samples.csv \
#   --out tmp/celeba/image/prelabel_gdino-tiny.csv \
#   --model gdino-tiny \
#   --classes head \
#   --batch 1 \
#   --device 0
# '
# step '
# uv run python scripts/train.py fit \
#   --config configs/experiments/bed_4_mobilenet_v3_small.yaml
# '
# step '
# uv run python scripts/train.py fit \
#   --config configs/experiments/object_detect_COCO.yaml
# '
