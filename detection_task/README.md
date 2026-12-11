# Detection task (ViNDr-Mammo)

RetinaNet concept detectors (Mass, Suspicious Calcification, Focal Asymmetry) on six backbones:
Mammo-FM, Mammo-CLIP, DINOv2 small/base and DINOv3 small/base, all trained with the same Mammo-FM recipe.

```
launch_training_finetune.sh        train every model x concept, backbone fine-tuned  -> /workspace/outputs_finetune_val
launch_training_linear_probing.sh  same, backbone frozen                             -> /workspace/outputs_linear_probing_val
launch_eval_finetune.sh            evaluate on the ViNDr test split                   -> /workspace/eval/metrics_finetune_val
launch_eval_linear_probing.sh      same for linear probing                            -> /workspace/eval/metrics_linear_probing_val

dataset/    copy_dataset.sh (data to the pod), make_val_split.py (train/validation CSV)
dinov2/     train_detector.py, evaluate_detector.py
dinov3/     train_detector.py, evaluate_detector.py, setup_env.sh
mammo_fm/   evaluate_detector.py (Mammo-FM and Mammo-CLIP), activate_env.sh
figures/    PCA-RGB and comparison figures
```

Mammo-FM and Mammo-CLIP are trained with `/workspace/Mammo-FM/src/codebase/train_detector.py`.

Examples:

```bash
bash launch_training_finetune.sh                 # all 18 runs
bash launch_training_finetune.sh dinov3 mass     # only runs whose name contains every filter
SKIP_EXISTING=1 bash launch_training_finetune.sh # skip runs already trained
bash launch_eval_finetune.sh
```

Data: training reads `vindr_detection_v1_trainval.csv` (built automatically on the first run). The best
checkpoint is selected on held-out training studies. Evaluation reads the original
`vindr_detection_v1_folds.csv` test split. The DINO backbones receive their own ImageNet input normalisation
(`--input-norm dino`).
