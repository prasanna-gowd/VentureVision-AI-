"""
VentureVision AI — Model Evaluation
Confusion matrix, ROC-AUC, classification report, and visualization data.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, f1_score
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.preprocessing import generate_synthetic_dataset, DataPipeline


def load_model(path="data/best_model.keras"):
    """Load trained model from disk."""
    if not os.path.exists(path):
        path = "data/venturevision_model.keras"
    return tf.keras.models.load_model(path)


def evaluate_model(model, X_text_test, X_num_test, y_test, threshold=0.5):
    """
    Full evaluation suite:
    - Accuracy, Precision, Recall, F1
    - Confusion Matrix
    - ROC-AUC + curve data
    - Precision-Recall curve data
    """
    # Raw predictions
    y_pred_prob = model.predict([X_text_test, X_num_test], verbose=0).flatten()
    y_pred = (y_pred_prob >= threshold).astype(int)

    # --- Core Metrics ---
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_prob)

    # --- Confusion Matrix ---
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # --- Classification Report ---
    report = classification_report(y_test, y_pred, target_names=["Failure", "Success"], output_dict=True)

    # --- ROC Curve ---
    fpr, tpr, roc_thresholds = roc_curve(y_test, y_pred_prob)

    # --- Precision-Recall Curve ---
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_test, y_pred_prob)

    results = {
        "accuracy": float(accuracy),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "classification_report": report,
        "roc_curve": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
        },
        "pr_curve": {
            "precision": pr_precision.tolist(),
            "recall": pr_recall.tolist(),
        },
        "prediction_distribution": {
            "mean": float(np.mean(y_pred_prob)),
            "std": float(np.std(y_pred_prob)),
            "min": float(np.min(y_pred_prob)),
            "max": float(np.max(y_pred_prob)),
        },
    }

    return results


def print_evaluation(results):
    """Pretty-print evaluation results."""
    print("\n" + "=" * 70)
    print("  VentureVision AI — Evaluation Results")
    print("=" * 70)

    print(f"\n  Accuracy:    {results['accuracy']:.4f}")
    print(f"  F1 Score:    {results['f1_score']:.4f}")
    print(f"  ROC-AUC:     {results['roc_auc']:.4f}")

    cm = results["confusion_matrix"]
    print(f"\n  Confusion Matrix:")
    print(f"  +-------------+----------+----------+")
    print(f"  |             | Pred: 0  | Pred: 1  |")
    print(f"  +-------------+----------+----------+")
    print(f"  | Actual: 0   |  {cm['true_negative']:>5}   |  {cm['false_positive']:>5}   |")
    print(f"  | Actual: 1   |  {cm['false_negative']:>5}   |  {cm['true_positive']:>5}   |")
    print(f"  +-------------+----------+----------+")

    report = results["classification_report"]
    print(f"\n  Classification Report:")
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"  {'-'*52}")
    for cls in ["Failure", "Success"]:
        r = report[cls]
        print(f"  {cls:<12} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1-score']:>10.4f} {r['support']:>10.0f}")

    dist = results["prediction_distribution"]
    print(f"\n  Prediction Distribution:")
    print(f"  Mean: {dist['mean']:.4f} | Std: {dist['std']:.4f} | Min: {dist['min']:.4f} | Max: {dist['max']:.4f}")
    print("=" * 70)


def run_evaluation():
    """Standalone evaluation from saved model and data."""
    print("Loading model and data...")
    model = load_model()

    df = pd.read_csv("data/startup_dataset.csv")
    pipeline = DataPipeline()
    pipeline.load("data")
    
    from sklearn.model_selection import train_test_split
    _, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["success"])
    
    X_text_test = pipeline._process_text(test_df["pitch"].values)
    num_cols = ["budget", "market_saturation", "team_size",
                "founder_experience", "time_to_mvp", "burn_rate", "marketing_spend"]
    X_num_test = pipeline.scaler.transform(test_df[num_cols].values)
    y_test = test_df["success"].values.astype(np.float32)

    results = evaluate_model(model, X_text_test, X_num_test, y_test)
    print_evaluation(results)

    # Save results
    save_results = {k: v for k, v in results.items() if k not in ["roc_curve", "pr_curve"]}
    with open("data/evaluation_results.json", "w") as f:
        json.dump(save_results, f, indent=2)
    print("\nResults saved to data/evaluation_results.json")

    return results


if __name__ == "__main__":
    run_evaluation()
