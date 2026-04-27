"""
VentureVision AI — Training Pipeline
Synthetic data generation → preprocessing → model training with callbacks.
"""

import os
import sys
import json
import numpy as np
import tensorflow as tf
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.build_model import build_venture_model, get_model_summary
from utils.preprocessing import generate_synthetic_dataset, DataPipeline

# ─── Configuration ───────────────────────────────────────────────────────────
CONFIG = {
    "n_samples": 1000,
    "test_size": 0.2,
    "epochs": 15,
    "batch_size": 64,
    "learning_rate": 1e-3,
    "patience_early_stop": 5,
    "patience_lr_reduce": 3,
    "seed": 42,
    "model_save_path": "data/venturevision_model.keras",
    "best_model_path": "data/best_model.keras",
    "history_path": "data/training_history.json",
}


def setup_seed(seed):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_callbacks(config):
    """Configure training callbacks."""
    callbacks = [
        # Stop training when validation loss stops improving
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config["patience_early_stop"],
            restore_best_weights=True,
            verbose=1,
            mode="min",
        ),
        # Save best model checkpoint
        tf.keras.callbacks.ModelCheckpoint(
            filepath=config["best_model_path"],
            monitor="val_auc",
            save_best_only=True,
            verbose=1,
            mode="max",
        ),
        # Reduce learning rate on plateau
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=config["patience_lr_reduce"],
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    return callbacks


def train():
    """Full training pipeline."""
    print("=" * 70)
    print("  VentureVision AI — Training Pipeline")
    print("=" * 70)

    setup_seed(CONFIG["seed"])
    os.makedirs("data", exist_ok=True)

    # ─── Step 1: Generate Synthetic Dataset ──────────────────────────────
    print("\n[1/5] Generating synthetic dataset...")
    df = generate_synthetic_dataset(n_samples=CONFIG["n_samples"], seed=CONFIG["seed"])
    df.to_csv("data/startup_dataset.csv", index=False)
    print(f"  → Dataset shape: {df.shape}")
    print(f"  → Class distribution:\n{df['success'].value_counts().to_string()}")

    # ─── Step 2: Preprocess Data ─────────────────────────────────────────
    print("\n[2/5] Preprocessing data...")
    pipeline = DataPipeline()
    (X_text_train, X_num_train, y_train), (X_text_test, X_num_test, y_test) = \
        pipeline.fit_transform(df, test_size=CONFIG["test_size"], seed=CONFIG["seed"])

    pipeline.save("data")
    print(f"  → Train samples: {len(y_train)} | Test samples: {len(y_test)}")
    print(f"  → Text shape: {X_text_train.shape} | Numerical shape: {X_num_train.shape}")
    print(f"  → Vocabulary size: {len(pipeline.tokenizer.word_index)}")

    # ─── Step 3: Build Model ─────────────────────────────────────────────
    print("\n[3/5] Building hybrid neural network...")
    model = build_venture_model(learning_rate=CONFIG["learning_rate"])
    summary = get_model_summary(model)
    print(summary)
    print(f"\n  → Total parameters: {model.count_params():,}")

    # ─── Step 4: Train Model ─────────────────────────────────────────────
    print(f"\n[4/5] Training for up to {CONFIG['epochs']} epochs...")
    print("-" * 70)

    callbacks = get_callbacks(CONFIG)

    history = model.fit(
        [X_text_train, X_num_train],
        y_train,
        validation_data=([X_text_test, X_num_test], y_test),
        epochs=CONFIG["epochs"],
        batch_size=CONFIG["batch_size"],
        callbacks=callbacks,
        verbose=1,
    )

    # ─── Step 5: Save Artifacts ──────────────────────────────────────────
    print("\n[5/5] Saving artifacts...")

    # Save final model
    model.save(CONFIG["model_save_path"])
    print(f"  → Model saved: {CONFIG['model_save_path']}")

    # Save training history
    history_dict = {}
    for key, values in history.history.items():
        history_dict[key] = [float(v) for v in values]
    history_dict["epochs_trained"] = len(history.history["loss"])
    history_dict["timestamp"] = datetime.now().isoformat()
    history_dict["config"] = CONFIG

    with open(CONFIG["history_path"], "w") as f:
        json.dump(history_dict, f, indent=2)
    print(f"  → History saved: {CONFIG['history_path']}")

    # ─── Final Summary ───────────────────────────────────────────────────
    final_metrics = {k: v[-1] for k, v in history.history.items()}
    print("\n" + "=" * 70)
    print("  Training Complete!")
    print("=" * 70)
    print(f"  Final Training Loss:      {final_metrics.get('loss', 0):.4f}")
    print(f"  Final Training Accuracy:  {final_metrics.get('accuracy', 0):.4f}")
    print(f"  Final Val Loss:           {final_metrics.get('val_loss', 0):.4f}")
    print(f"  Final Val Accuracy:       {final_metrics.get('val_accuracy', 0):.4f}")
    print(f"  Final Val AUC:            {final_metrics.get('val_auc', 0):.4f}")
    print(f"  Final Val Precision:      {final_metrics.get('val_precision', 0):.4f}")
    print(f"  Final Val Recall:         {final_metrics.get('val_recall', 0):.4f}")
    print("=" * 70)

    return model, history


if __name__ == "__main__":
    train()
