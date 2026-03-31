import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ==============================
# Paths
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
REAL_DIR = os.path.join(DATASET_DIR, "real")
FAKE_DIR = os.path.join(DATASET_DIR, "fake")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# ==============================
# Feature Extraction (8 features)
# ==============================
def extract_features(image_path):
    img = Image.open(image_path).convert("RGB").resize((64, 64))
    arr = np.array(img) / 255.0

    mean_color = arr.mean(axis=(0, 1))      # 3
    std_color = arr.std(axis=(0, 1))         # 3

    gray = arr.mean(axis=2)
    edge_strength = (
        np.abs(np.diff(gray, axis=0)).mean() +
        np.abs(np.diff(gray, axis=1)).mean()
    )                                        # 1

    color_diff = (
        np.abs(np.diff(arr, axis=0)).mean() +
        np.abs(np.diff(arr, axis=1)).mean()
    )                                        # 1

    return np.concatenate([
        mean_color,
        std_color,
        [edge_strength, color_diff]
    ])  # → (8 features)

# ==============================
# Load Dataset
# ==============================
X, y = [], []

for folder, label in [(REAL_DIR, 0), (FAKE_DIR, 1)]:
    for file in os.listdir(folder):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(folder, file)
            try:
                feat = extract_features(path)
                X.append(feat)
                y.append(label)
            except Exception as e:
                print("Skipping:", file, e)

X = np.array(X)
y = np.array(y)

print(f"✅ Loaded {len(X)} images with {X.shape[1]} features")

# ==============================
# Train / Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    stratify=y,
    random_state=42
)

# ==============================
# Model Pipeline (IMPORTANT)
# ==============================
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

print("🧠 Training image model...")
model.fit(X_train, y_train)

# ==============================
# Evaluation
# ==============================
y_pred = model.predict(X_test)
print(f"🎯 Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(classification_report(y_test, y_pred, target_names=["REAL", "AI"]))

# ==============================
# Save Model
# ==============================
joblib.dump(model, os.path.join(MODEL_DIR, "image_model.pkl"))
print("💾 Image model saved successfully!")
