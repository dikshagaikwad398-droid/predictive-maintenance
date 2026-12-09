import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

FEATURES = ["temperature_c", "vibration_mms", "pressure_bar", "rpm", "current_amp"]
TARGET = "failure_within_24h"


def generate_historical_data(n_samples: int = 12000) -> pd.DataFrame:
    """Generates labeled industrial telemetry with realistic failure signatures."""
    rng = np.random.default_rng(42)

    df = pd.DataFrame({
        "temperature_c": rng.normal(65.0, 8.0, n_samples),
        "vibration_mms": rng.normal(2.5, 0.8, n_samples),
        "pressure_bar": rng.normal(6.0, 0.5, n_samples),
        "rpm": rng.normal(1500.0, 100.0, n_samples),
        "current_amp": rng.normal(12.0, 1.5, n_samples),
    })

    # Inject 3% missing sensor values to simulate real-world packet drops
    missing_mask = rng.random(df.shape) < 0.03
    df = df.mask(missing_mask)

    # Underlying physical degradation logic
    risk_score = (
        0.09 * (df["temperature_c"].fillna(65.0) - 65.0)
        + 1.35 * (df["vibration_mms"].fillna(2.5) - 2.5)
        - 0.95 * (df["pressure_bar"].fillna(6.0) - 6.0)
        + 0.35 * (df["current_amp"].fillna(12.0) - 12.0)
        + rng.normal(0, 0.45, n_samples)
    )
    failure_prob = 1 / (1 + np.exp(-(risk_score - 2.3)))
    df[TARGET] = (failure_prob > 0.5).astype(int)

    df.to_csv("data/historical_sensors.csv", index=False)
    return df


def train_pipeline():
    df = generate_historical_data()
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save training baseline stats for live sensor drift detection
    baseline_stats = {
        col: {"mean": float(X_train[col].mean()), "std": float(X_train[col].std())}
        for col in FEATURES
    }
    with open("models/baseline_stats.json", "w") as f:
        json.dump(baseline_stats, f, indent=2)

    # End-to-end preprocessing + XGBoost classifier
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print(f"Validation ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print(classification_report(y_test, y_pred))

    joblib.dump(pipeline, "models/failure_model.joblib")
    print("Saved model to models/failure_model.joblib")


if __name__ == "__main__":
    train_pipeline()
