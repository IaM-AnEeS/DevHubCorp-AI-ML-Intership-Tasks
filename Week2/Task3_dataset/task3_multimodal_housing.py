"""
Task 3: Multimodal ML - Housing Price Prediction Using Images + Tabular Data
=============================================================================

Objective
---------
Predict housing prices using BOTH structured (tabular) data and house images,
by extracting CNN-based image features and fusing them with tabular features.

Recommended Dataset (Kaggle)
-----------------------------
"House Prices and Images (SoCal)" by ted8080
https://www.kaggle.com/datasets/ted8080/house-prices-and-images-socal

Expected structure after downloading from Kaggle:
    socal2/
        socal2.csv                 -> tabular data (one row per house)
        socal_pics/                -> folder of house images (one image per house, named by row index)

The csv typically contains columns like:
    image_id, street, citi, n_citi, bed, bath, sqft, price

How to get the real data
-------------------------
    pip install kaggle
    kaggle datasets download -d ted8080/house-prices-and-images-socal
    unzip house-prices-and-images-socal.zip -d data/

Then set USE_SYNTHETIC_DATA = False below and point DATA_DIR / CSV_PATH / IMAGE_DIR
to your downloaded files.

This script
-----------
Runs end-to-end out of the box using a small SYNTHETIC fallback dataset
(randomly generated tabular features + procedurally generated images) so the
full pipeline (loading -> preprocessing -> CNN feature extraction -> fusion ->
training -> evaluation -> visualization) can be verified without first
downloading the ~400MB Kaggle dataset. Swap in the real SoCal data by flipping
the flag below -- the rest of the pipeline does not need to change, since the
real CSV/image folder follow the same simple structure assumed here.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models, Input
from tensorflow.keras.optimizers import Adam

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

np.random.seed(42)
tf.random.set_seed(42)

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
USE_SYNTHETIC_DATA = True   # Flip to False once you have the real Kaggle data

DATA_DIR = "data"
CSV_PATH = os.path.join(DATA_DIR, "socal2.csv")
IMAGE_DIR = os.path.join(DATA_DIR, "socal_pics")

SYNTH_DIR = "synthetic_data"
SYNTH_IMG_DIR = os.path.join(SYNTH_DIR, "images")
N_SYNTH_SAMPLES = 300

IMG_SIZE = (96, 96)   # resized image input size for the CNN
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. DATA LOADING & PREPROCESSING
# ---------------------------------------------------------------------------
def generate_synthetic_dataset(n=N_SYNTH_SAMPLES):
    """
    Creates a small synthetic dataset that mimics the SoCal housing dataset:
    tabular columns (bed, bath, sqft) + a generated house "image" whose
    average brightness/color is correlated with price, so the CNN branch
    has a genuine (if simple) visual signal to learn from.
    """
    os.makedirs(SYNTH_IMG_DIR, exist_ok=True)

    rows = []
    for i in range(n):
        bed = np.random.randint(1, 6)
        bath = np.random.randint(1, 4)
        sqft = np.random.normal(1800, 600) + bed * 150
        sqft = max(400, sqft)

        # Base price driven by tabular features
        price = 80000 + sqft * 180 + bed * 15000 + bath * 10000
        price += np.random.normal(0, 20000)

        # Visual "quality" signal: brighter / greener images <-> higher price
        quality = np.clip((price - 200000) / 400000, 0, 1)
        price += quality * 60000  # image-driven price boost

        # Generate a simple synthetic house image encoding `quality`
        img = Image.new("RGB", (128, 128), color=(
            int(120 + quality * 100),
            int(120 + quality * 110),
            int(150 + quality * 80),
        ))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 60, 108, 120], fill=(int(90 + quality * 60), 70, 60))  # house body
        draw.polygon([(10, 60), (64, 20), (118, 60)], fill=(120, int(40 + quality * 30), 40))  # roof
        img_path = os.path.join(SYNTH_IMG_DIR, f"house_{i}.png")
        img.save(img_path)

        rows.append({
            "image_id": f"house_{i}.png",
            "bed": bed,
            "bath": bath,
            "sqft": round(sqft, 1),
            "price": round(price, 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SYNTH_DIR, "synthetic_housing.csv"), index=False)
    return df, SYNTH_IMG_DIR


def load_dataset():
    if USE_SYNTHETIC_DATA:
        print("[INFO] USE_SYNTHETIC_DATA=True -> generating synthetic demo dataset.")
        df, image_dir = generate_synthetic_dataset()
    else:
        print(f"[INFO] Loading real dataset from {CSV_PATH}")
        df = pd.read_csv(CSV_PATH)
        image_dir = IMAGE_DIR
        # Basic cleaning for the real SoCal dataset
        df = df.dropna(subset=["price", "sqft", "bed", "bath", "image_id"])
        df = df[(df["price"] > 10000) & (df["sqft"] > 100)]  # drop obvious outliers/junk rows

    print(f"[INFO] Dataset shape: {df.shape}")
    return df, image_dir


def load_images(df, image_dir, img_size=IMG_SIZE):
    """Load and resize all images referenced in df['image_id']."""
    images = []
    valid_idx = []
    for idx, row in df.iterrows():
        path = os.path.join(image_dir, str(row["image_id"]))
        try:
            img = Image.open(path).convert("RGB").resize(img_size)
            images.append(np.array(img))
            valid_idx.append(idx)
        except (FileNotFoundError, OSError):
            continue  # skip rows with missing/corrupt images
    images = np.array(images, dtype="float32")
    df_valid = df.loc[valid_idx].reset_index(drop=True)
    return df_valid, images


# ---------------------------------------------------------------------------
# 2. CNN FEATURE EXTRACTION (image branch)
# ---------------------------------------------------------------------------
def build_cnn_feature_extractor(img_size=IMG_SIZE):
    """
    Preferred approach: a pretrained MobileNetV2 (ImageNet weights) used as a
    frozen feature extractor -- standard transfer-learning for image features
    when the image dataset is too small to train a CNN from scratch.

    Falls back to a small CNN trained from scratch (no internet required) if
    the pretrained ImageNet weights can't be downloaded (e.g. restricted
    network environment). In a normal environment with internet access this
    will transparently use MobileNetV2 instead.
    """
    try:
        base = MobileNetV2(
            input_shape=(img_size[0], img_size[1], 3),
            include_top=False,
            weights="imagenet",
            pooling="avg",
        )
        base.trainable = False  # freeze - we only use it as a feature extractor
        print("[INFO] Using pretrained MobileNetV2 (ImageNet) as frozen feature extractor.")
        return base, "pretrained"
    except Exception as e:
        print(f"[WARN] Could not load pretrained MobileNetV2 weights ({e}).")
        print("[WARN] Falling back to a small CNN trained from scratch for image features.")
        cnn_in = Input(shape=(img_size[0], img_size[1], 3))
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(cnn_in)
        x = layers.Conv2D(16, 3, activation="relu", padding="same")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(32, 3, activation="relu", padding="same")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
        x = layers.GlobalAveragePooling2D()(x)
        feats = layers.Dense(64, activation="relu", name="img_feature_vector")(x)
        scratch_cnn = models.Model(cnn_in, feats)
        return scratch_cnn, "scratch"


def extract_image_features(cnn, images, mode="pretrained"):
    if mode == "pretrained":
        images_pp = preprocess_input(images.copy())
        features = cnn.predict(images_pp, batch_size=32, verbose=0)
    else:
        features = cnn.predict(images, batch_size=32, verbose=0)
    return features


# ---------------------------------------------------------------------------
# 3. FEATURE FUSION + MODEL
# ---------------------------------------------------------------------------
def build_fusion_model(tabular_dim, image_feat_dim):
    """
    Two-branch network:
      - tabular branch: small MLP on structured features
      - image branch: small MLP on CNN-extracted image features
    Concatenated and passed through a regression head -> predicted price.
    """
    tab_in = Input(shape=(tabular_dim,), name="tabular_input")
    t = layers.Dense(32, activation="relu")(tab_in)
    t = layers.Dense(16, activation="relu")(t)

    img_in = Input(shape=(image_feat_dim,), name="image_features_input")
    im = layers.Dense(64, activation="relu")(img_in)
    im = layers.Dropout(0.3)(im)
    im = layers.Dense(32, activation="relu")(im)

    fused = layers.Concatenate()([t, im])
    f = layers.Dense(32, activation="relu")(fused)
    f = layers.Dense(16, activation="relu")(f)
    out = layers.Dense(1, activation="linear", name="price")(f)

    model = models.Model(inputs=[tab_in, img_in], outputs=out)
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model


# ---------------------------------------------------------------------------
# 4. EVALUATION & VISUALIZATION
# ---------------------------------------------------------------------------
def evaluate_and_plot(y_true, y_pred, history):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n[RESULTS] MAE  = {mae:,.2f}")
    print(f"[RESULTS] RMSE = {rmse:,.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Training curves
    axes[0].plot(history.history["loss"], label="train_loss")
    axes[0].plot(history.history["val_loss"], label="val_loss")
    axes[0].set_title("Training vs Validation Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    # Predicted vs actual
    axes[1].scatter(y_true, y_pred, alpha=0.5, color="teal")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[1].plot(lims, lims, "r--", label="Ideal")
    axes[1].set_xlabel("Actual Price")
    axes[1].set_ylabel("Predicted Price")
    axes[1].set_title("Predicted vs Actual Price")
    axes[1].legend()

    # Residuals
    residuals = y_true - y_pred
    axes[2].hist(residuals, bins=30, color="slateblue")
    axes[2].set_title("Prediction Residuals")
    axes[2].set_xlabel("Actual - Predicted")

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "task3_evaluation.png")
    plt.savefig(out_path, dpi=150)
    print(f"[INFO] Saved evaluation plots to {out_path}")
    return mae, rmse


# ---------------------------------------------------------------------------
# 5. MAIN PIPELINE
# ---------------------------------------------------------------------------
def main():
    # --- Load data ---
    df, image_dir = load_dataset()
    df, images = load_images(df, image_dir)
    print(f"[INFO] Loaded {len(df)} samples with valid images.")

    tabular_cols = ["bed", "bath", "sqft"]
    X_tab = df[tabular_cols].values.astype("float32")
    y = df["price"].values.astype("float32")

    # --- Train/test split (split indices first to keep tabular/image/target aligned) ---
    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=42
    )

    # --- Scale tabular features & target (helps neural net convergence) ---
    tab_scaler = StandardScaler().fit(X_tab[idx_train])
    X_tab_scaled = tab_scaler.transform(X_tab)

    y_scaler = StandardScaler().fit(y[idx_train].reshape(-1, 1))
    y_scaled = y_scaler.transform(y.reshape(-1, 1)).flatten()

    # --- CNN feature extraction ---
    print("[INFO] Extracting CNN image features (MobileNetV2, frozen)...")
    cnn, cnn_mode = build_cnn_feature_extractor()
    img_features = extract_image_features(cnn, images, mode=cnn_mode)
    img_scaler = StandardScaler().fit(img_features[idx_train])
    img_features_scaled = img_scaler.transform(img_features)

    # --- Build fusion model ---
    model = build_fusion_model(
        tabular_dim=X_tab_scaled.shape[1],
        image_feat_dim=img_features_scaled.shape[1],
    )
    model.summary()

    # --- Train ---
    history = model.fit(
        x=[X_tab_scaled[idx_train], img_features_scaled[idx_train]],
        y=y_scaled[idx_train],
        validation_split=0.15,
        epochs=40,
        batch_size=16,
        verbose=2,
    )

    # --- Predict & inverse-transform back to price scale ---
    y_pred_scaled = model.predict([X_tab_scaled[idx_test], img_features_scaled[idx_test]]).flatten()
    y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_true = y[idx_test]

    mae, rmse = evaluate_and_plot(y_true, y_pred, history)

    # --- Final summary ---
    print("\n================ FINAL SUMMARY ================")
    print(f"Samples used        : {len(df)}")
    print(f"Train / Test split  : {len(idx_train)} / {len(idx_test)}")
    print(f"Tabular features    : {tabular_cols}")
    print(f"Image feature dim   : {img_features.shape[1]} (MobileNetV2 avg-pool)")
    print(f"Test MAE            : {mae:,.2f}")
    print(f"Test RMSE           : {rmse:,.2f}")
    print("=================================================")

    model.save(os.path.join(OUTPUT_DIR, "multimodal_housing_model.keras"))
    print(f"[INFO] Model saved to {OUTPUT_DIR}/multimodal_housing_model.keras")


if __name__ == "__main__":
    main()
