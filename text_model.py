"""
Training + Real-time prediction + URL news detection.

Generates:
    models/text_pipeline.pkl
"""

import os
import re
import random
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from scipy.stats import expon
import joblib

# =======================================================
# CONFIG
# =======================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DATA_DIR = "datasets"
FAKE_CSV = os.path.join(DATA_DIR, "fake_links.csv")
TRUE_CSV = os.path.join(DATA_DIR, "true_links.csv")

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "text_pipeline.pkl")
os.makedirs(MODEL_DIR, exist_ok=True)

# =======================================================
# CLEAN TEXT
# =======================================================
URL_RE = re.compile(r"https?://\S+|www\.\S+")
PUNCT_RE = re.compile(r"[^\w\s]")

def clean_text(s: str) -> str:
    if pd.isna(s):
        return ""
    s = s.strip()
    s = URL_RE.sub(" ", s)
    s = s.replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s)
    s = s.lower()
    s = PUNCT_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# =======================================================
# URL → TEXT EXTRACTION
# =======================================================
def extract_text_from_url(url):
    """Extract readable text from news websites."""
    try:
        html = requests.get(url, timeout=10).text
        soup = BeautifulSoup(html, "html.parser")

        paragraphs = soup.find_all("p")
        article = " ".join([p.get_text().strip() for p in paragraphs])

        return clean_text(article)
    except:
        return ""

# =======================================================
# LOAD DATA
# =======================================================
def load_datasets():
    fake = pd.read_csv(FAKE_CSV)
    real = pd.read_csv(TRUE_CSV)

    text_col = "title"

    fake_df = fake[[text_col]].copy()
    real_df = real[[text_col]].copy()

    fake_df["text"] = fake_df[text_col]
    real_df["text"] = real_df[text_col]

    fake_df["label"] = 0
    real_df["label"] = 1

    df = pd.concat([fake_df[["text","label"]], real_df[["text","label"]]])
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    return df

# =======================================================
# TRAIN MODEL
# =======================================================
def train_and_save_model():
    print("Loading dataset...")
    df = load_datasets()
    df["text"] = df["text"].apply(clean_text)

    train_df, test_df = train_test_split(
        df, test_size=0.1, stratify=df["label"], random_state=SEED
    )

    X_train, y_train = train_df["text"], train_df["label"]
    X_test, y_test = test_df["text"], test_df["label"]

    tfidf = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english"
    )

    svc = LinearSVC(class_weight="balanced", max_iter=15000)
    clf = CalibratedClassifierCV(svc, cv=3, method="sigmoid")

    pipeline = Pipeline([("tfidf", tfidf), ("clf", clf)])

    param_dist = {
        "tfidf__max_features": [10000, 20000],
        "tfidf__ngram_range": [(1,1), (1,2)],
        "tfidf__min_df": [1, 2],
        "clf__estimator__C": expon(scale=0.3),
    }

    cv = StratifiedKFold(n_splits=4, shuffle=True)

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=10,
        scoring="f1_weighted",
        n_jobs=-1,
        cv=cv,
        refit=True,
        random_state=SEED
    )

    search.fit(X_train, y_train)
    model = search.best_estimator_

    # Save model
    joblib.dump(model, MODEL_PATH)
    print("\nModel saved:", MODEL_PATH)

# =======================================================
# REAL-TIME PREDICTION
# =======================================================
_model_cache = None

def load_model():
    global _model_cache
    if _model_cache is None:
        _model_cache = joblib.load(MODEL_PATH)
    return _model_cache

def predict_text(text: str):
    model = load_model()
    cleaned = clean_text(text)
    probs = model.predict_proba([cleaned])[0]
    label = int(np.argmax(probs))  # 0 fake, 1 real
    return label, float(probs[0]), float(probs[1])

def predict_url(url: str):
    article = extract_text_from_url(url)
    if article.strip() == "":
        return "NO_TEXT", 0, 0
    return predict_text(article)

# =======================================================
# MAIN
# =======================================================
if __name__ == "__main__":
    train_and_save_model()

    test_url = "https://www.bbc.com/news/world"
    label, fake, real = predict_url(test_url)

    print("\nURL:", test_url)
    print("Prediction:", "REAL" if label == 1 else "FAKE")
    print("Fake Prob:", fake)
    print("Real Prob:", real)
