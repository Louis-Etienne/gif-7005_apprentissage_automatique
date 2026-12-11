# PCA-RGB task

Dense-feature comparison of the six detection backbones (Mammo-FM, Mammo-CLIP, DINOv2 small/base,
DINOv3 small/base). Each backbone's last feature map is projected to RGB with a PCA fitted on
breast-tissue tokens. Every model is forwarded at the input size that yields the same token grid.

```
launch_pca_rgb_pretrained.sh   pretrained weights                          -> /workspace/eval/pca_rgb
launch_pca_rgb_finetuned.sh    best-mAP checkpoint per model x concept      -> /workspace/eval/pca_rgb_finetuned

figures/make_pca_rgb_figure.py
```

Run in the DINOv3 env (`detection_task/dinov3/setup_env.sh`, Python >= 3.10). DINOv2 and DINOv3 are
built by importing `detection_task/dinov2/train_detector.py` and `detection_task/dinov3/train_detector.py`.
Mammo-FM and Mammo-CLIP use EfficientNet-B5 from `/workspace/Mammo-FM/src/codebase`. Pretrained CLIP
weights and the DINO cache live in `/workspace/checkpoints`.

Examples:

```bash
bash launch_pca_rgb_pretrained.sh
bash launch_pca_rgb_finetuned.sh                       # default /workspace/eval/pca_rgb_finetuned
bash launch_pca_rgb_pretrained.sh /workspace/eval/pca_rgb
```

Both write `pca_rgb_comparison.png`, one PNG per model, and `input_gt/` (the mammogram with boxes).
The first argument is the output directory.

Images: the launchers take the first 2 test images per concept (Mass, Suspicious Calcification,
Focal Asymmetry) from `vindr_detection_v1_folds.csv` after `head(2254)`, the same subset as detection.
An image is used once. Boxes come from the `resized_*` columns.

The fine-tuned launcher reads `*_best_auroc.pth` under
`/workspace/outputs_finetune_val/<model>_<task>/`. A missing concept leaves that row black. A model
with no checkpoint is dropped. Pass a checkpoint yourself with
`--detector-ckpt key@Concept=/path/to.pth` (the concept limits that checkpoint to those rows).

Keep this protocol when changing the figure:

- Shared token grid, default 48x28. Input side is grid times stride: 32 EfficientNet, 16 DINOv3, 14 DINOv2.
- Fit the PCA per backbone. When rows of one model use different checkpoints, fit one PCA per checkpoint. Colours match across images of that fit, not across models.
- Grid cells whose mean intensity is below 0.05 are background: excluded from the fit, drawn black.
- Pretrained DINO uses ImageNet normalisation. Mammo-FM and Mammo-CLIP use the Mammo mean and std. A fine-tuned DINO uses `input_norm` stored in the checkpoint (`dino` is ImageNet; missing or `mammo_fm` is Mammo).
- The feature is EfficientNet C5, or the last ViT block (`get_intermediate_layers`, normalised, reshaped).
