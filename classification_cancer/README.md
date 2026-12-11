# Classification task (RSNA)

Cancer vs no cancer on [RSNA Breast Cancer Detection](https://www.kaggle.com/competitions/rsna-breast-cancer-detection). Four frozen backbones, one linear probe each: DINOv2 ViT-S, DINOv3 ViT-S/16, Mammo-FM, and Mammo-CLIP EfficientNet-B5.

```
scripts/download_full_rsna.py              DICOMs from Kaggle, one file at a time, resumable
scripts/extract_rsna.py                    same images from data/raw/rsna-breast-cancer-detection.zip
scripts/prepare_rsna_splits.py             patient-disjoint train / validation / test
scripts/download_dinov3.py                 facebook/dinov3-vits16-pretrain-lvd1689m -> models/dinov3
scripts/download_mammoclip.py              Mammo-CLIP B5 checkpoint -> models/mammoclip

scripts/extract_embeddings_dinov2_gpu.py   facebook/dinov2-small, 384-d
scripts/extract_embeddings_dinov3.py       local DINOv3, 384-d
scripts/extract_embeddings_mammofm.py      mammofm.features(..., "rsna"), pooled, 2048-d
scripts/extract_embeddings_mammoclip.py    image encoder only, 2048-d

scripts/train_classifier_dinov2.py         validation selection only
scripts/train_classifier_dinov3.py
scripts/train_classifier_mammofm.py
scripts/train_classifier_mammoclip.py
scripts/evaluate_final.py                  locked models and thresholds, test once
```

Run from this directory. Paths inside the scripts are relative to it. `data/`, `models/`, and `external/` stay out of Git.

## Setup

Python >= 3.10.

```bash
uv sync
uv sync --extra notebooks   # only for 01_exploration_rsna.ipynb
```

Kaggle CLI authenticated, and the competition rules accepted. DINOv3 is gated: accept the model terms, then `hf auth login`, before `download_dinov3.py`. DINOv2 (`facebook/dinov2-small`) is fetched by the extractor on first use.

Mammo-FM is the `mammofm` package (`mf.features(dicom, "rsna")`). It is not in `pyproject.toml`; install it in this environment before the Mammo-FM extractor.

Mammo-CLIP loads its image encoder from `external/Mammo-CLIP/src/codebase` (`breastclip.model.modules`). Clone [batmanlab/Mammo-CLIP](https://github.com/batmanlab/Mammo-CLIP) there, then download the checkpoint.

```bash
python scripts/download_dinov3.py
python scripts/download_mammoclip.py
```

## Data

`data/raw/train.csv` is the competition training CSV. Images land in `data/raw/train_images/<patient_id>/<image_id>.dcm` (54,706 files). Either download them, or extract a local zip. Both skip DICOMs already present.

```bash
python scripts/download_full_rsna.py
python -u scripts/extract_rsna.py
python scripts/prepare_rsna_splits.py
```

`prepare_rsna_splits.py` groups by `patient_id`, takes the patient's max `cancer` label, and splits 70% / 15% / 15% with `train_test_split(..., stratify=..., random_state=42)`. No patient appears in two splits. Expected image counts, which the extractors and `evaluate_final.py` check:

| split | images |
| --- | ---: |
| train | 38341 |
| validation | 8184 |
| test | 8181 |

The test split has 177 positive images. `evaluate_final.py` refuses any other test size or positive count.

A pilot subset is `download_pilot_rsna.py <csv>` plus `extract_embeddings_dinov2.py <csv> train|validation`. The full run uses `extract_embeddings_dinov2_gpu.py`.

## Embeddings

Backbones stay frozen. Each vector is `data/processed/embeddings/<model>/<split>/<patient_id>_<image_id>.npy`. An existing file is skipped; `--verify-existing` reloads it before skipping. Interrupted runs resume.

DICOM prep for DINOv2, DINOv3, and Mammo-CLIP: invert `MONOCHROME1`, min-max to 8-bit, repeat to RGB. DINOv2 then thumbnails to 518 px and uses the Hugging Face processor. DINOv3 uses the processor shipped in `models/dinov3`. Mammo-CLIP resizes to 1520×912 and applies its mean and std (`0.3089279`, `0.25053555408335154`). Mammo-FM uses the package's RSNA preprocessing and keeps `after_pooling`.

```bash
python -u scripts/extract_embeddings_dinov2_gpu.py --split all --batch-size 8
python -u scripts/extract_embeddings_dinov3.py --splits train validation test
python -u scripts/extract_embeddings_mammofm.py --splits train validation test
python -u scripts/extract_embeddings_mammoclip.py --splits train validation test
```

A short check, two validation images, does not replace the full extraction:

```bash
python -u scripts/extract_embeddings_dinov3.py --splits validation --max-images 2
python -u scripts/extract_embeddings_mammoclip.py --splits validation --max-images 2
```

## Classifiers

`StandardScaler` then `LogisticRegression` (`lbfgs`, `max_iter=3000`, `random_state=42`). Grid: `C` in `{0.001, 0.01, 0.1, 1, 10}` and `class_weight` in `{balanced, None}`. The kept model is the one with the highest validation AUPRC; AUROC breaks ties. The decision threshold maximizes F2 on validation. Test labels are not read unless `--evaluate-test` is passed.

```bash
python scripts/train_classifier_dinov2.py
python scripts/train_classifier_dinov3.py
python scripts/train_classifier_mammofm.py
python scripts/train_classifier_mammoclip.py
```

Each run writes `results/<model>/`: `model.joblib`, `selection.json`, `hyperparameter_search.csv`, `validation_predictions.csv`, `training.log`, and ROC, precision-recall, and confusion figures.

`analyze_dinov2_views.py` breaks the DINOv2 validation predictions down by view. It does not read the test split.

## Final test

`evaluate_final.py` loads the four `model.joblib` files and the thresholds in `selection.json`, scores the test embeddings once, and writes `results/final_evaluation/comparison_test.csv`, `comparison_test.json`, and one predictions CSV per model. It checks the test split (8181 images, 177 positives) before scoring.

```bash
python scripts/evaluate_final.py
```
