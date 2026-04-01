"""
train_model.py  (v2 — Profile-Aware)
Generates synthetic training data that incorporates BMI and activity level
alongside nutritional 7-day averages, then trains a Random Forest Classifier
to predict nutritional deficiency status.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ── Paths ──────────────────────────────────────────────────────────────────────
MODEL_DIR  = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "nutrition_model.pkl")
LE_PATH    = os.path.join(MODEL_DIR, "label_encoder.pkl")

# ── Feature list (must match recommender.py) ───────────────────────────────────
# Two new profile features: bmi, activity_level_enc (0=Sedentary … 4=Extremely Active)
FEATURES = [
    "avg_protein",
    "avg_iron",
    "avg_vitamin_c",
    "avg_fiber",
    "avg_calories",
    "bmi",               # NEW
    "activity_level_enc",# NEW  (0-4)
]

# ── Nutrient realistic ranges (7-day daily averages) ──────────────────────────
NORMAL_RANGES = {
    "avg_protein":   (50,  120),    # grams
    "avg_iron":      (10,  30),     # mg
    "avg_vitamin_c": (65,  300),    # mg
    "avg_fiber":     (20,  45),     # grams
    "avg_calories":  (1600, 2800),  # kcal
}

DEFICIENT_OVERRIDES = {
    "protein_deficient": {"avg_protein":   (10,  39)},
    "iron_deficient":    {"avg_iron":      (1,   7.9)},
    "vitamin_deficient": {"avg_vitamin_c": (5,   49.9)},
    "fiber_deficient":   {"avg_fiber":     (3,   14.9)},
}

np.random.seed(42)


def _sample_row(label: str) -> dict:
    """Generate one synthetic training row for the given label."""
    row      = {}
    overrides = DEFICIENT_OVERRIDES.get(label, {})

    for col, (lo, hi) in NORMAL_RANGES.items():
        if col in overrides:
            lo, hi = overrides[col]
        row[col] = round(float(np.random.uniform(lo, hi)), 2)

    # ── Profile features ───────────────────────────────────────────────────────
    # BMI range encompasses underweight (17) to obese (38)
    row["bmi"]                = round(float(np.random.uniform(17.5, 38.0)), 1)
    # Activity: 0=Sedentary, 1=Lightly Active, 2=Moderately Active,
    #           3=Very Active, 4=Extremely Active
    row["activity_level_enc"] = int(np.random.randint(0, 5))

    return row


def generate_synthetic_dataset(n_samples: int = 600) -> pd.DataFrame:
    """
    Generate a balanced synthetic dataset.
    Returns a DataFrame with feature columns + 'label'.
    """
    labels    = [
        "balanced", "protein_deficient", "iron_deficient",
        "vitamin_deficient", "fiber_deficient",
    ]
    rows      = []
    per_class = n_samples // len(labels)
    remainder = n_samples % len(labels)

    for idx, lbl in enumerate(labels):
        count = per_class + (1 if idx < remainder else 0)
        for _ in range(count):
            r = _sample_row(lbl)
            r["label"] = lbl
            rows.append(r)

    df = (
        pd.DataFrame(rows)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )
    print(f"[train_model] Synthetic dataset: {len(df)} rows")
    print(f"  Distribution:\n{df['label'].value_counts().to_string()}\n")
    return df


def train_and_save_model(df: pd.DataFrame):
    """Train Random Forest, print metrics, and persist model + label encoder."""
    X = df[FEATURES].values
    y = df["label"].values

    le    = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.20, random_state=42, stratify=y_enc
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=le.classes_)

    print("=" * 60)
    print(f"  Model features : {FEATURES}")
    print(f"  Accuracy       : {acc * 100:.2f}%")
    print("=" * 60)
    print("\nClassification Report:\n")
    print(report)

    # Feature importance printout
    importances = dict(zip(FEATURES, clf.feature_importances_))
    print("Feature Importances:")
    for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
        bar = "█" * int(imp * 40)
        print(f"  {feat:<22} {bar}  ({imp:.3f})")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(le,  LE_PATH)
    print(f"\n[train_model] Model saved   → {MODEL_PATH}")
    print(f"[train_model] Encoder saved → {LE_PATH}")
    return clf, le


def main():
    print("\n" + "=" * 60)
    print("   AI Nutrition Advisor — Model Training  (v2 Profile-Aware)")
    print("=" * 60 + "\n")
    df = generate_synthetic_dataset(n_samples=600)
    train_and_save_model(df)
    print("\n[train_model] ✅ Done.  Run:  streamlit run app.py\n")


if __name__ == "__main__":
    main()
