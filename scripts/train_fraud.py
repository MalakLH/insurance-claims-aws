"""
Fraud Detection Model Training Script with Ablation Study

This script implements a reproducible fraud detection training pipeline with:
- Leakage-free feature engineering
- Ablation study (Logistic Regression, Tabular XGBoost, Multimodal XGBoost)
- Probability calibration on validation set
- Routing threshold selection for 20% review budget
- SHAP-based explanations
- Comprehensive test set evaluation
"""

import ast
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Constants
WORKSPACE_ROOT = Path(__file__).parent.parent
DATA_DIR = WORKSPACE_ROOT / "data" / "processed" / "splits"
OUTPUT_DIR = WORKSPACE_ROOT / "artifacts" / "fraud_xgb_v1"
RANDOM_STATE = 42

# Feature sets
TABULAR_FEATURES = [
    # Demographics
    "AGE",
    "TENURE",
    "MARITAL_STATUS",
    "EMPLOYMENT_STATUS",
    "NO_OF_FAMILY_MEMBERS",
    "HOUSE_TYPE",
    "SOCIAL_CLASS",
    "CUSTOMER_EDUCATION_LEVEL",
    # Location
    "CITY",
    "STATE",
    "INCIDENT_STATE",
    "INCIDENT_CITY",
    # Policy & claim
    "PREMIUM_AMOUNT",
    "CLAIM_AMOUNT",
    "RISK_SEGMENTATION",
    # Incident details
    "INCIDENT_SEVERITY",
    "AUTHORITY_CONTACTED",
    "ANY_INJURY",
    "POLICE_REPORT_AVAILABLE",
    "INCIDENT_HOUR_OF_THE_DAY",
    # Engineered time features
    "report_delay_days",
    "policy_age_days",
]

# Visual features to add for multimodal model
VISUAL_FEATURES = [
    "num_linked_images",
    "mean_damage_ratio",
    "max_damage_ratio",
    "min_damage_ratio",
    "std_damage_ratio",
    "severity_damage_mismatch",
]

MULTIMODAL_FEATURES = TABULAR_FEATURES + VISUAL_FEATURES

# Columns to exclude (IDs and post-investigation fields)
EXCLUDE_COLUMNS = [
    "TRANSACTION_ID",
    "CUSTOMER_ID",
    "POLICY_NUMBER",
    "AGENT_ID",
    "TXN_DATE_TIME",
    "POLICY_EFF_DT",
    "LOSS_DT",
    "REPORT_DT",
    "linked_image_ids",
    "linked_damage_ratios",
    "INSURANCE_TYPE",  # Single value, no variance
    "POSTAL_CODE",  # Too high cardinality, use STATE instead
]


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train, validation, and test splits from CSV files.

    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    logger.info("Loading data splits from %s", DATA_DIR)

    date_columns = ["TXN_DATE_TIME", "POLICY_EFF_DT", "LOSS_DT", "REPORT_DT"]

    train_df = pd.read_csv(DATA_DIR / "train.csv", parse_dates=date_columns)
    val_df = pd.read_csv(DATA_DIR / "val.csv", parse_dates=date_columns)
    test_df = pd.read_csv(DATA_DIR / "test.csv", parse_dates=date_columns)

    logger.info("Loaded train: %d rows", len(train_df))
    logger.info("Loaded val: %d rows", len(val_df))
    logger.info("Loaded test: %d rows", len(test_df))

    # Parse stringified list columns
    for df in [train_df, val_df, test_df]:
        df["linked_image_ids"] = df["linked_image_ids"].apply(
            lambda x: ast.literal_eval(x) if pd.notna(x) and x != "[]" else []
        )
        df["linked_damage_ratios"] = df["linked_damage_ratios"].apply(
            lambda x: ast.literal_eval(x) if pd.notna(x) and x != "[]" else []
        )

    return train_df, val_df, test_df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer leakage-free features from raw data.

    Args:
        df: Input dataframe with raw features

    Returns:
        DataFrame with engineered features added
    """
    logger.info("Engineering features for %d rows", len(df))

    df = df.copy()

    # Time-based features
    df["report_delay_days"] = (df["REPORT_DT"] - df["LOSS_DT"]).dt.days
    df["policy_age_days"] = (df["LOSS_DT"] - df["POLICY_EFF_DT"]).dt.days

    # Visual damage features
    df["num_linked_images"] = df["linked_image_ids"].apply(len)
    df["max_damage_ratio"] = df["linked_damage_ratios"].apply(
        lambda x: max(x) if len(x) > 0 else 0.0
    )
    df["min_damage_ratio"] = df["linked_damage_ratios"].apply(
        lambda x: min(x) if len(x) > 0 else 0.0
    )
    df["std_damage_ratio"] = df["linked_damage_ratios"].apply(
        lambda x: np.std(x) if len(x) > 1 else 0.0
    )

    # Severity rank (0 = Minor Loss, 1 = Major Loss, 2 = Total Loss)
    severity_map = {"Minor Loss": 0, "Major Loss": 1, "Total Loss": 2}
    df["severity_rank"] = df["INCIDENT_SEVERITY"].map(severity_map).fillna(0)

    # Consistency feature: mismatch between claimed severity and visual damage
    df["severity_damage_mismatch"] = abs(
        df["severity_rank"] / 2.0 - df["mean_damage_ratio"]
    )

    logger.info("Feature engineering complete")

    return df


def build_pipeline(
    feature_set: list[str], model_type: str = "xgboost"
) -> Pipeline:
    """
    Build a scikit-learn pipeline with preprocessing and classifier.

    Args:
        feature_set: List of feature names to use
        model_type: Either 'xgboost' or 'logistic'

    Returns:
        scikit-learn Pipeline
    """
    # Identify numeric and categorical features
    numeric_features = [
        f
        for f in feature_set
        if f
        in [
            "AGE",
            "TENURE",
            "PREMIUM_AMOUNT",
            "CLAIM_AMOUNT",
            "INCIDENT_HOUR_OF_THE_DAY",
            "report_delay_days",
            "policy_age_days",
            "NO_OF_FAMILY_MEMBERS",
            "num_linked_images",
            "mean_damage_ratio",
            "max_damage_ratio",
            "min_damage_ratio",
            "std_damage_ratio",
            "severity_damage_mismatch",
        ]
    ]

    categorical_features = [f for f in feature_set if f not in numeric_features]

    logger.info("Numeric features (%d): %s", len(numeric_features), numeric_features)
    logger.info(
        "Categorical features (%d): %s", len(categorical_features), categorical_features
    )

    # Build preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )

    # Build classifier
    if model_type == "xgboost":
        # scale_pos_weight = (1 - fraud_rate) / fraud_rate = 94.64 / 5.36 ≈ 17.6
        classifier = xgb.XGBClassifier(
            scale_pos_weight=17.6,
            learning_rate=0.05,
            max_depth=4,
            n_estimators=100,
            random_state=RANDOM_STATE,
            tree_method="hist",
            eval_metric="aucpr",
        )
    else:  # logistic
        classifier = LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
        )

    # Combine into pipeline
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])

    return pipeline


def train_and_calibrate(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    calibration_method: str = "sigmoid",
) -> Pipeline:
    """
    Train pipeline on training data and calibrate on validation data.

    Args:
        pipeline: Scikit-learn pipeline
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        calibration_method: 'sigmoid' or 'isotonic'

    Returns:
        Pipeline with calibrated probabilities
    """
    from sklearn.calibration import CalibratedClassifierCV
    
    logger.info("Training pipeline on %d samples", len(X_train))
    
    # Train on training data, calibrate on validation data using 2-fold approach
    # Combine datasets
    X_combined = pd.concat([X_train, X_val], axis=0, ignore_index=True)
    y_combined = pd.concat([y_train, y_val], axis=0, ignore_index=True)
    
    # Create indices for custom CV split
    # Fold 0: train on X_train, calibrate on X_val
    train_idx = list(range(len(X_train)))
    val_idx = list(range(len(X_train), len(X_train) + len(X_val)))
    
    logger.info("Calibrating on %d validation samples", len(X_val))
    
    # Use CalibratedClassifierCV with custom cv
    calibrated = CalibratedClassifierCV(
        estimator=pipeline, cv=[(train_idx, val_idx)], method=calibration_method, n_jobs=-1
    )
    calibrated.fit(X_combined, y_combined)

    return calibrated


def select_routing_threshold(
    y_true: np.ndarray, y_pred_proba: np.ndarray, review_budget: float = 0.20
) -> tuple[float, dict[str, float]]:
    """
    Select routing threshold to achieve target review budget.

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        review_budget: Target review rate (e.g., 0.20 for 20%)

    Returns:
        Tuple of (threshold, metrics_dict)
    """
    # Sort predictions descending and find threshold at review_budget quantile
    threshold = float(np.percentile(y_pred_proba, (1 - review_budget) * 100))

    # Compute metrics at this threshold
    y_pred = (y_pred_proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    metrics = {
        "threshold": threshold,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "review_rate": float(np.mean(y_pred)),
    }

    logger.info(
        "Selected threshold %.4f for review budget %.1f%% (actual: %.1f%%)",
        threshold,
        review_budget * 100,
        metrics["review_rate"] * 100,
    )
    logger.info("  Precision: %.3f, Recall: %.3f, F1: %.3f", precision, recall, f1)

    return threshold, metrics


def evaluate_model(
    model: CalibratedClassifierCV,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    model_name: str,
) -> dict[str, Any]:
    """
    Evaluate model on test set.

    Args:
        model: Trained and calibrated model
        X_test: Test features
        y_test: Test labels
        threshold: Routing threshold
        model_name: Name for logging

    Returns:
        Dictionary of evaluation metrics
    """
    logger.info("Evaluating %s on %d test samples", model_name, len(X_test))

    # Predict probabilities
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= threshold).astype(int)

    # Compute metrics
    pr_auc = average_precision_score(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    brier = brier_score_loss(y_test, y_pred_proba)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "model_name": model_name,
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "brier_score": float(brier),
        "precision": float(precision),
        "recall": float(recall),
        "recall_at_20pct_review": float(recall),  # Using selected threshold
        "f1": float(f1),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "review_rate": float(np.mean(y_pred)),
    }

    logger.info("  PR-AUC: %.4f, ROC-AUC: %.4f, Brier: %.4f", pr_auc, roc_auc, brier)
    logger.info("  Precision: %.3f, Recall: %.3f, F1: %.3f", precision, recall, f1)
    logger.info("  Confusion Matrix - TN: %d, FP: %d, FN: %d, TP: %d", tn, fp, fn, tp)

    return metrics


def compute_shap_explanations(
    model: CalibratedClassifierCV,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_names: list[str],
    top_k: int = 10,
) -> dict[str, Any]:
    """
    Compute SHAP explanations for the model.

    Args:
        model: Trained model
        X_train: Training features (for SHAP background)
        X_test: Test features
        feature_names: Original feature names
        top_k: Number of top features to return

    Returns:
        Dictionary with SHAP summary and reason code templates
    """
    logger.info("Computing SHAP explanations for top %d features", top_k)

    # Extract the base XGBoost classifier
    base_estimator = model.calibrated_classifiers_[0].estimator

    # Get the XGBClassifier from the pipeline
    xgb_classifier = base_estimator.named_steps["classifier"]

    # Transform the data through preprocessing
    X_train_transformed = base_estimator.named_steps["preprocessor"].transform(X_train)
    X_test_transformed = base_estimator.named_steps["preprocessor"].transform(X_test)

    # Get feature names after one-hot encoding
    transformed_feature_names = base_estimator.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    # Create SHAP explainer
    explainer = shap.TreeExplainer(xgb_classifier)
    shap_values = explainer.shap_values(X_test_transformed)

    # Handle Explanation object if returned
    if hasattr(shap_values, "values"):
        shap_values = shap_values.values

    # Compute mean absolute SHAP values
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

    # Get top-k features
    top_indices = np.argsort(mean_abs_shap)[-top_k:][::-1]
    top_features = [
        {
            "feature_name": str(transformed_feature_names[i]),
            "mean_abs_shap": float(mean_abs_shap[i]),
        }
        for i in top_indices
    ]

    # Create human-readable reason code templates
    reason_code_templates = {
        "report_delay_days": "High report delay (+{contribution:.2f})",
        "policy_age_days": "Policy age anomaly (+{contribution:.2f})",
        "severity_damage_mismatch": "Visual damage mismatch with claimed severity (+{contribution:.2f})",
        "mean_damage_ratio": "Visual damage extent (+{contribution:.2f})",
        "CLAIM_AMOUNT": "Claim amount ({contribution:+.2f})",
        "PREMIUM_AMOUNT": "Premium level ({contribution:+.2f})",
        "AUTHORITY_CONTACTED": "Authority contact status ({contribution:+.2f})",
        "POLICE_REPORT_AVAILABLE": "Police report status ({contribution:+.2f})",
        "ANY_INJURY": "Injury reported ({contribution:+.2f})",
        "INCIDENT_SEVERITY": "Incident severity ({contribution:+.2f})",
    }

    logger.info("Top 5 features by SHAP importance:")
    for i, feat in enumerate(top_features[:5], 1):
        logger.info("  %d. %s: %.4f", i, feat["feature_name"], feat["mean_abs_shap"])

    return {
        "top_features": top_features,
        "reason_code_templates": reason_code_templates,
        "explainer_type": "shap.TreeExplainer",
    }


def main():
    """Main training pipeline."""
    logger.info("=" * 80)
    logger.info("Fraud Detection Model Training Pipeline")
    logger.info("=" * 80)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", OUTPUT_DIR)

    # Load data
    train_df, val_df, test_df = load_splits()

    # Check fraud rate
    fraud_rate_train = train_df["fraud_label"].mean()
    fraud_rate_val = val_df["fraud_label"].mean()
    fraud_rate_test = test_df["fraud_label"].mean()
    logger.info("Fraud rates - Train: %.2f%%, Val: %.2f%%, Test: %.2f%%",
                fraud_rate_train * 100, fraud_rate_val * 100, fraud_rate_test * 100)

    # Engineer features
    train_df = engineer_features(train_df)
    val_df = engineer_features(val_df)
    test_df = engineer_features(test_df)

    # Prepare data for training
    y_train = train_df["fraud_label"]
    y_val = val_df["fraud_label"]
    y_test = test_df["fraud_label"]

    # Models to train
    models_config = [
        ("Logistic Regression (Tabular)", "logistic", TABULAR_FEATURES),
        ("XGBoost Tabular", "xgboost", TABULAR_FEATURES),
        ("XGBoost Multimodal", "xgboost", MULTIMODAL_FEATURES),
    ]

    trained_models = []
    ablation_results = []

    # Train all models
    logger.info("\n" + "=" * 80)
    logger.info("Training Models")
    logger.info("=" * 80)

    for model_name, model_type, features in models_config:
        logger.info("\n--- Training: %s ---", model_name)
        logger.info("Features: %d", len(features))

        X_train = train_df[features]
        X_val = val_df[features]
        X_test = test_df[features]

        # Build and train pipeline
        pipeline = build_pipeline(features, model_type)
        calibrated_model = train_and_calibrate(pipeline, X_train, y_train, X_val, y_val)

        trained_models.append((model_name, calibrated_model, features, X_train, X_test))

    # Select threshold using multimodal model on validation set
    logger.info("\n" + "=" * 80)
    logger.info("Selecting Routing Threshold (20%% Review Budget)")
    logger.info("=" * 80)

    multimodal_model = trained_models[2][1]  # XGBoost Multimodal
    X_val_multimodal = val_df[MULTIMODAL_FEATURES]
    y_val_pred_proba = multimodal_model.predict_proba(X_val_multimodal)[:, 1]
    threshold, threshold_metrics = select_routing_threshold(
        y_val.values, y_val_pred_proba, review_budget=0.20
    )

    # Evaluate all models on test set
    logger.info("\n" + "=" * 80)
    logger.info("Test Set Evaluation")
    logger.info("=" * 80)

    for model_name, calibrated_model, features, _, X_test in trained_models:
        X_test_subset = test_df[features]
        metrics = evaluate_model(
            calibrated_model, X_test_subset, y_test, threshold, model_name
        )
        ablation_results.append(metrics)

    # Compute SHAP for multimodal model
    logger.info("\n" + "=" * 80)
    logger.info("Computing SHAP Explanations")
    logger.info("=" * 80)

    _, multimodal_model, multimodal_features, X_train_mm, X_test_mm = trained_models[2]
    X_train_mm_subset = train_df[multimodal_features]
    X_test_mm_subset = test_df[multimodal_features]
    shap_summary = compute_shap_explanations(
        multimodal_model,
        X_train_mm_subset,
        X_test_mm_subset,
        multimodal_features,
        top_k=10,
    )

    # Save artifacts
    logger.info("\n" + "=" * 80)
    logger.info("Saving Artifacts")
    logger.info("=" * 80)

    # Save calibrated pipeline
    pipeline_path = OUTPUT_DIR / "fraud_pipeline.joblib"
    joblib.dump(multimodal_model, pipeline_path)
    logger.info("Saved calibrated pipeline to %s", pipeline_path)

    # Save raw XGBoost booster
    base_xgb = multimodal_model.calibrated_classifiers_[0].estimator.named_steps[
        "classifier"
    ]
    booster_path = OUTPUT_DIR / "fraud_xgb_booster.ubj"
    base_xgb.save_model(booster_path)
    logger.info("Saved XGBoost booster to %s", booster_path)

    # Save comprehensive metrics
    metrics_output = {
        "model_version": "v1",
        "training_date": pd.Timestamp.now().isoformat(),
        "random_state": RANDOM_STATE,
        "fraud_rate": {
            "train": float(fraud_rate_train),
            "val": float(fraud_rate_val),
            "test": float(fraud_rate_test),
        },
        "routing_threshold": {
            "value": threshold,
            "review_budget": 0.20,
            **threshold_metrics,
        },
        "ablation_results": ablation_results,
        "shap_summary": shap_summary,
        "feature_sets": {
            "tabular": TABULAR_FEATURES,
            "visual": VISUAL_FEATURES,
            "multimodal": MULTIMODAL_FEATURES,
        },
    }

    metrics_path = OUTPUT_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_output, f, indent=2)
    logger.info("Saved metrics to %s", metrics_path)

    # Print summary table
    logger.info("\n" + "=" * 80)
    logger.info("ABLATION STUDY RESULTS (Test Set)")
    logger.info("=" * 80)
    logger.info(
        "%-35s %8s %8s %8s %8s",
        "Model",
        "PR-AUC",
        "ROC-AUC",
        "Brier",
        "Recall@20%",
    )
    logger.info("-" * 80)
    for result in ablation_results:
        logger.info(
            "%-35s %8.4f %8.4f %8.4f %8.4f",
            result["model_name"],
            result["pr_auc"],
            result["roc_auc"],
            result["brier_score"],
            result["recall_at_20pct_review"],
        )
    logger.info("=" * 80)

    logger.info("\nTraining pipeline complete!")


if __name__ == "__main__":
    main()
