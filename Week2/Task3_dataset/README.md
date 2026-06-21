# Task 3: Multimodal ML — Housing Price Prediction Using Images + Tabular Data

## Objective
Predict housing prices using **both** structured tabular data (bedrooms, bathrooms,
square footage) **and** house images, by fusing CNN-extracted image features with
tabular features in a single neural network.

## Dataset
**Recommended (Kaggle):** [House Prices and Images (SoCal)](https://www.kaggle.com/datasets/ted8080/house-prices-and-images-socal)
by ted8080 — ~15,000 SoCal homes, each with tabular fields (`bed`, `bath`, `sqft`, `price`)
and one matching listing photo.

```bash
pip install kaggle
kaggle datasets download -d ted8080/house-prices-and-images-socal
unzip house-prices-and-images-socal.zip -d data/
```

Expected layout:
```
data/
  socal2.csv
  socal_pics/   (one image per row, matched via image_id)
```

> This repo ships with `USE_SYNTHETIC_DATA = True` by default so the full pipeline
> runs immediately without first downloading the ~400MB Kaggle dataset. Set it to
> `False` and point `CSV_PATH` / `IMAGE_DIR` at the real files to train on the
> actual SoCal data — no other code changes are needed.

## Methodology / Approach
1. **Data loading & preprocessing** — load tabular CSV + matching images, drop
   rows with missing/corrupt images or obvious outliers, resize images to 96x96.
2. **CNN image feature extraction** — MobileNetV2 (ImageNet-pretrained) used as a
   frozen feature extractor via transfer learning. Falls back automatically to a
   small CNN trained from scratch if pretrained weights can't be downloaded
   (e.g. offline / restricted network environments).
3. **Feature fusion** — a two-branch Keras model: a small MLP on standardized
   tabular features, a small MLP on CNN image features, concatenated and passed
   through a regression head.
4. **Training** — Adam optimizer, MSE loss, target and inputs standardized,
   80/20 train/test split with a validation split for monitoring.
5. **Evaluation** — MAE and RMSE on the held-out test set, plus training-curve,
   predicted-vs-actual, and residual-distribution plots.

## Key Results / Observations (synthetic demo run)
- Test MAE: ≈ **$14,600**
- Test RMSE: ≈ **$19,700**
- Predicted-vs-actual scatter tracks the ideal diagonal closely, and residuals
  are roughly centered at zero, confirming the fusion model learns a coherent
  signal from both modalities (see `outputs/task3_evaluation.png`).
- On the real SoCal dataset, image quality/condition cues (curb appeal,
  lighting, lot size) typically explain a meaningful share of price variance
  beyond `bed`/`bath`/`sqft` alone — this is the main value of the multimodal
  approach over a tabular-only baseline.

## Files
- `task3_multimodal_housing.py` — full pipeline (data loading → CNN feature
  extraction → fusion model → training → evaluation → visualization)
- `outputs/task3_evaluation.png` — loss curves, predicted-vs-actual, residuals
- `outputs/multimodal_housing_model.keras` — trained model
- `synthetic_data/` — generated demo data (tabular CSV + images)

## How to Run
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib pillow
python task3_multimodal_housing.py
```

## Skills Demonstrated
- Multimodal machine learning (image + tabular fusion)
- Convolutional Neural Networks (CNNs) / transfer learning
- Feature fusion architecture design in Keras
- Regression modeling and evaluation (MAE, RMSE)
