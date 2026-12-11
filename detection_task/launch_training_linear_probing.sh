#!/usr/bin/env bash
# Train the RetinaNet concept detectors of every backbone x concept on ViNDr, backbone frozen, only the detector head is trained (--freeze_backbone y).
# Each run goes to /workspace/outputs_linear_probing_val/<model>_<task>/{checkpoints,logs,tensorboard}. The best checkpoint is
# selected on held-out training studies (dataset/make_val_split.py), never on the ViNDr test split. Once a run has
# finished all its epochs, only its *_best_auroc.pth and last-epoch checkpoints are kept. A failing run is logged
# and skipped; a summary is printed at the end. Evaluate afterwards with launch_eval_linear_probing.sh.
#
# Usage:
#   bash launch_training_linear_probing.sh                  # every model x concept
#   bash launch_training_linear_probing.sh dinov3 mass      # only runs whose name contains all the filters
#   SKIP_EXISTING=1 bash launch_training_linear_probing.sh  # skip runs that already have a *_best_auroc.pth
# DINOv3 weights are gated: on the first run set DINOV3_WEIGHTS to Meta's emailed URL (or a local .pth);
# they are cached in /workspace/checkpoints and reused afterwards.
set -uo pipefail

TASK_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REGIME=linear_probing
FREEZE_BACKBONE=y

OUTPUTS_DIR=${OUTPUTS_DIR:-/workspace/outputs_${REGIME}_val}
LOG_DIR=${LOG_DIR:-$OUTPUTS_DIR/logs_launch}
DATA_DIR=/workspace/data/vindr_png
TRAINVAL_CSV=$DATA_DIR/vindr_detection_v1_trainval.csv
MAMMO_FM_CODEBASE=/workspace/Mammo-FM/src/codebase
DINOV3_PYTHON=/workspace/conda/dinov3/bin/python
MAMMO_FM_PYTHON=/workspace/conda/mammo_fm/bin/python
SKIP_EXISTING=${SKIP_EXISTING:-0}
DINOV3_WEIGHTS="${DINOV3_WEIGHTS:-}"
EPOCHS=120

MODELS=(mammo_fm mammo_clip dinov2_small dinov2_base dinov3_small dinov3_base)
TASKS=(mass suspicious_calcification focal_asymmetry)
declare -A CONCEPTS=(
  [mass]="Mass"
  [suspicious_calcification]="Suspicious Calcification"
  [focal_asymmetry]="Focal Asymmetry"
)

COMMON_ARGS=(
  --data-dir "$DATA_DIR"
  --img-dir "$DATA_DIR/images_png"
  --csv-file "$TRAINVAL_CSV"
  --dataset ViNDr
  --epochs "$EPOCHS"
  --batch-size 7
  --freeze_backbone "$FREEZE_BACKBONE"
  --data_frac 1.0
  --print-freq 5000
  --log-freq 300
  --running-interactive n
  --focal-alpha 0.25
  --focal-gamma 2.0
  --score-threshold 0.05
)

# Keep only *_best_auroc.pth and the last-epoch checkpoint of a finished run (also drops *_last.pth).
prune_checkpoints() {
  local ckpt_dir=$1 last_epoch="_epoch_$((EPOCHS - 1)).pth"
  if [[ -z $(find "$ckpt_dir" -name "*$last_epoch" | head -n 1) ]]; then
    echo "    [keep all] no *$last_epoch, run not finished"
    return
  fi
  local n
  n=$(find "$ckpt_dir" -name "*.pth" ! -name "*_best_auroc.pth" ! -name "*$last_epoch" -print -delete | wc -l)
  echo "    pruned $n checkpoints (kept best_auroc + epoch $((EPOCHS - 1)))"
}

# Train/validation CSV (validation = held-out training studies), built once.
if [[ ! -f "$TRAINVAL_CSV" ]]; then
  "$MAMMO_FM_PYTHON" "$TASK_DIR/dataset/make_val_split.py" --data-dir "$DATA_DIR" || exit 1
fi

mkdir -p "$LOG_DIR"
succeeded=()
failed=()
skipped=()

for model in "${MODELS[@]}"; do
  for task in "${TASKS[@]}"; do
    run="${model}_${task}"
    for filter in "$@"; do
      [[ "$run" == *"$filter"* ]] || continue 2
    done

    run_dir="$OUTPUTS_DIR/$run"
    if [[ "$SKIP_EXISTING" == "1" ]] && [[ -n $(find "$run_dir" -name "*_best_auroc.pth" 2>/dev/null | head -n 1) ]]; then
      echo "[skip] $run: checkpoint already in $run_dir"
      skipped+=("$run (already trained)")
      continue
    fi

    case "$model" in
      mammo_fm)
        python_bin=$MAMMO_FM_PYTHON
        cmd=("$MAMMO_FM_CODEBASE/train_detector.py" --arch breast_clip_det_b5
             --clip_chk_pt_path /workspace/checkpoints/Mammo-FM_BatmanlabTrained_CLIP.tar)
        ;;
      mammo_clip)
        python_bin=$MAMMO_FM_PYTHON
        cmd=("$MAMMO_FM_CODEBASE/train_detector.py" --arch breast_clip_det_b5
             --clip_chk_pt_path /workspace/checkpoints/b5-model-best-epoch-7.tar)
        ;;
      dinov2_*)
        python_bin=$MAMMO_FM_PYTHON
        arch=$([[ "$model" == *_small ]] && echo dinov2_vits14 || echo dinov2_vitb14)
        cmd=("$TASK_DIR/dinov2/train_detector.py" --mammo-fm-codebase "$MAMMO_FM_CODEBASE"
             --arch "$arch" --dinov2-cache-dir /workspace/checkpoints --resume auto)
        ;;
      dinov3_*)
        python_bin=$DINOV3_PYTHON
        arch=$([[ "$model" == *_small ]] && echo dinov3_vits16 || echo dinov3_vitb16)
        cmd=("$TASK_DIR/dinov3/train_detector.py" --mammo-fm-codebase "$MAMMO_FM_CODEBASE"
             --arch "$arch" --dinov3-cache-dir /workspace/checkpoints --resume auto)
        if [[ -n "$DINOV3_WEIGHTS" ]]; then cmd+=(--dinov3-weights "$DINOV3_WEIGHTS"); fi
        ;;
    esac

    log="$LOG_DIR/$run.log"
    echo "=== $run | $REGIME | concept=${CONCEPTS[$task]} | freeze_backbone=$FREEZE_BACKBONE"
    echo "    log: $log"
    if "$python_bin" -u "${cmd[@]}" "${COMMON_ARGS[@]}" \
        --concepts "${CONCEPTS[$task]}" \
        --checkpoints "$run_dir/checkpoints" \
        --output_path "$run_dir/logs" \
        --tensorboard-path "$run_dir/tensorboard" > "$log" 2>&1; then
      echo "    done"
      prune_checkpoints "$run_dir/checkpoints"
      succeeded+=("$run")
    else
      echo "    FAILED (see $log), checkpoints kept"
      failed+=("$run")
    fi
  done
done

echo
echo "===================== Summary ($REGIME) ====================="
echo "Succeeded (${#succeeded[@]}):"; printf '  %s\n' "${succeeded[@]}"
echo "Failed (${#failed[@]}):";       printf '  %s\n' "${failed[@]}"
echo "Skipped (${#skipped[@]}):";     printf '  %s\n' "${skipped[@]}"

[[ ${#failed[@]} -eq 0 ]]
