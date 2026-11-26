"""
Production Training Pipeline for Customer Churn Prediction
Improvements over Colab script:
- Dynamic path resolution (works locally, in Docker, and on Cloud platforms)
- Compares Logistic Regression, Random Forest, and Gradient Boosting; saves the best model
- Uses sklearn ColumnTransformer + Pipeline (eliminates train/serve skew & unseen category crashes)
- Exports evaluation metrics & feature importances as JSON for the live web dashboard
"""

import json
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_PATH = os.path.join(BASE_DIR, "data", "churn.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def generate_sample_dataset(path: str, n_samples: int = 1200) -> pd.DataFrame:
    """Generates a realistic Telecom Churn dataset if churn.csv is not provided yet."""
    rng = np.random.default_rng(42)
    tenure = rng.integers(1, 73, size=n_samples)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], p=[0.55, 0.24, 0.21], size=n_samples
    )
    internet = rng.choice(["Fiber optic", "DSL", "No"], p=[0.44, 0.34, 0.22], size=n_samples)
    tech_support = np.where(
        internet == "No", "No internet service", rng.choice(["Yes", "No"], p=[0.35, 0.65], size=n_samples)
    )
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n_samples,
    )
    monthly_charges = np.round(
        np.where(internet == "Fiber optic", rng.normal(85, 15, n_samples),
        np.where(internet == "DSL", rng.normal(55, 12, n_samples), rng.normal(22, 4, n_samples))),
        2,
    ).clip(18.0, 120.0)
    total_charges = np.round(monthly_charges * tenure + rng.normal(0, 20, n_samples), 2).clip(18.0, None)
    senior = rng.choice([0, 1], p=[0.84, 0.16], size=n_samples)
    partner = rng.choice(["Yes", "No"], size=n_samples)
    dependents = rng.choice(["Yes", "No"], p=[0.3, 0.7], size=n_samples)

    # Realistic churn probability signal
    logit = (
        -1.2
        - 0.035 * tenure
        + 0.022 * (monthly_charges - 50)
        + np.where(contract == "Month-to-month", 1.1, np.where(contract == "One year", 0.1, -0.8))
        + np.where(internet == "Fiber optic", 0.55, 0.0)
        + np.where(tech_support == "No", 0.45, 0.0)
        + np.where(payment == "Electronic check", 0.4, 0.0)
        + 0.3 * senior
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = np.where(rng.random(n_samples) < prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": [f"CUST-{10000 + i}" for i in range(n_samples)],
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "InternetService": internet,
            "TechSupport": tech_support,
            "Contract": contract,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Generated sample dataset at {path} ({len(df)} rows)")
    return df


def train_and_save(data_path: str = DEFAULT_DATA_PATH):
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Creating sample dataset so deployment works out-of-the-box...")
        df = generate_sample_dataset(data_path)
    else:
        df = pd.read_csv(data_path)

    df.columns = df.columns.str.strip()

    # Locate target column
    matches = [c for c in df.columns if c.lower().rstrip("?") == "churn"]
    if not matches:
        raise ValueError(f"Churn column not found. Columns: {df.columns.tolist()}")
    target_col = matches[0]

    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    # Drop ID columns
    id_names = {"customerid", "customer id", "phone", "id"}
    df = df.drop(columns=[c for c in df.columns if c.lower() in id_names])

    # Coerce numeric-looking text columns (like TotalCharges in Telco dataset)
    for col in df.columns:
        if col != target_col and df[col].dtype == object:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().mean() > 0.85:
                df[col] = converted

    # Normalize target to 0 / 1
    y_raw = df[target_col]
    if pd.api.types.is_numeric_dtype(y_raw):
        y = (y_raw.astype(float) > 0).astype(int)
    else:
        y = y_raw.astype(str).str.strip().str.lower().isin(["yes", "true", "1", "churn", "y"]).astype(int)

    X = df.drop(columns=[target_col])

    numeric_features = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    best_name = None
    best_score = -1.0
    best_pipeline = None
    leaderboard = {}

    for name, clf in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        roc = float(roc_auc_score(y_test, probs))
        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds))
        leaderboard[name] = {"roc_auc": round(roc, 4), "accuracy": round(acc, 4), "f1": round(f1, 4)}
        print(f"{name:22s} -> ROC-AUC: {roc:.4f} | Accuracy: {acc:.4f} | F1: {f1:.4f}")

        if roc > best_score:
            best_score = roc
            best_name = name
            best_pipeline = pipe

    y_pred = best_pipeline.predict(X_test)
    y_prob = best_pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, output_dict=True)

    # Extract feature importances / coefficients
    feature_names = best_pipeline.named_steps["preprocessor"].get_feature_names_out()
    clf = best_pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        importances = np.zeros(len(feature_names))

    top_idx = np.argsort(importances)[::-1][:12]
    top_features = [
        {"feature": feature_names[i].replace("num__", "").replace("cat__", ""), "importance": round(float(importances[i]), 4)}
        for i in top_idx
    ]

    # Build UI schema metadata so the web app adapts automatically to ANY churn.csv!
    schema = {}
    for col in numeric_features:
        schema[col] = {
            "type": "numeric",
            "min": float(X[col].min()),
            "max": float(X[col].max()),
            "default": float(X[col].median()),
            "is_int": bool(pd.api.types.is_integer_dtype(X[col])),
        }
    for col in categorical_features:
        options = sorted(X[col].dropna().astype(str).unique().tolist())
        schema[col] = {
            "type": "categorical",
            "options": options,
            "default": str(X[col].mode()[0]),
        }

    metadata = {
        "best_model": best_name,
        "leaderboard": leaderboard,
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred)), 4),
            "confusion_matrix": cm,
            "classification_report": report,
        },
        "top_features": top_features,
        "feature_order": list(X.columns),
        "schema": schema,
        "dataset_rows": int(len(df)),
        "churn_rate": round(float(y.mean() * 100), 2),
    }

    joblib.dump(best_pipeline, os.path.join(MODELS_DIR, "churn_pipeline.joblib"))
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved best model ({best_name}) and metadata.json to {MODELS_DIR}")
    return best_pipeline, metadata


if __name__ == "__main__":
    train_and_save()
