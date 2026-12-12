"""LSTM Autoencoder model, reconstruction error, thresholding, and checkpoint/resume."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class LSTMAutoencoderConfig:
    """Hyperparameters for the multivariate LSTM Autoencoder."""

    window_size: int = 24
    n_features: int = 6
    encoder_units: int = 64
    latent_dim: int = 32
    dropout: float = 0.10
    learning_rate: float = 1e-3
    batch_size: int = 32
    epochs: int = 40
    patience: int = 6
    error_metric: str = "mae"  # "mae" or "mse"
    threshold_method: str = "f1_optimal"  # "f1_optimal" or "percentile"
    normal_percentile: float = 95.0


def compute_reconstruction_errors(
    x_true: np.ndarray,
    x_pred: np.ndarray,
    metric: str = "mae",
) -> np.ndarray:
    """Compute per-sequence reconstruction error across timesteps and features."""
    diff = x_true - x_pred
    if metric == "mae":
        return np.mean(np.abs(diff), axis=(1, 2))
    if metric == "mse":
        return np.mean(np.square(diff), axis=(1, 2))
    raise ValueError(f"Unsupported reconstruction error metric: {metric}")


def select_anomaly_threshold(
    val_errors: np.ndarray,
    y_val: Optional[np.ndarray] = None,
    method: str = "f1_optimal",
    percentile: float = 95.0,
) -> Tuple[float, Dict[str, Any]]:
    """Select an anomaly threshold from validation reconstruction errors."""
    if (
        method == "f1_optimal"
        and y_val is not None
        and len(np.unique(y_val)) == 2
    ):
        candidates = np.unique(np.quantile(val_errors, np.linspace(0.05, 0.995, 200)))
        best_thr = float(candidates[0])
        best_f1 = -1.0
        for thr in candidates:
            preds = (val_errors >= thr).astype(np.int64)
            tp = int(np.sum((preds == 1) & (y_val == 1)))
            fp = int(np.sum((preds == 1) & (y_val == 0)))
            fn = int(np.sum((preds == 0) & (y_val == 1)))
            denom = 2 * tp + fp + fn
            f1 = (2.0 * tp / denom) if denom > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        return best_thr, {"method": "f1_optimal", "val_f1": float(best_f1)}

    if y_val is not None and np.any(y_val == 0):
        normal_errors = val_errors[y_val == 0]
    else:
        normal_errors = val_errors

    thr = float(np.percentile(normal_errors, percentile))
    return thr, {"method": "percentile", "percentile": float(percentile)}


def configure_tensorflow_hardware() -> Dict[str, Any]:
    """Detect GPU and enable memory growth, falling back cleanly to CPU."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
        return {"device": "GPU", "gpus": [g.name for g in gpus]}
    return {"device": "CPU", "gpus": []}


def build_lstm_autoencoder(config: LSTMAutoencoderConfig):
    """Build and compile a TensorFlow/Keras LSTM Autoencoder."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(config.window_size, config.n_features), name="vitals_seq")
    x = layers.LSTM(config.encoder_units, return_sequences=True, name="enc_lstm_1")(inputs)
    x = layers.Dropout(config.dropout, name="enc_dropout")(x)
    encoded = layers.LSTM(config.latent_dim, return_sequences=False, name="enc_lstm_2")(x)

    x = layers.RepeatVector(config.window_size, name="repeat_vec")(encoded)
    x = layers.LSTM(config.latent_dim, return_sequences=True, name="dec_lstm_1")(x)
    x = layers.Dropout(config.dropout, name="dec_dropout")(x)
    x = layers.LSTM(config.encoder_units, return_sequences=True, name="dec_lstm_2")(x)
    outputs = layers.TimeDistributed(
        layers.Dense(config.n_features), name="reconstructed_seq"
    )(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="lstm_autoencoder")
    loss_fn = "mae" if config.error_metric == "mae" else "mse"
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss=loss_fn,
    )
    return model


def train_with_checkpoint_resume(
    X_train: np.ndarray,
    X_val_normal: np.ndarray,
    config: LSTMAutoencoderConfig,
    checkpoint_dir: Path,
    resume: bool = True,
):
    """Train LSTM Autoencoder on normal sequences with Drive checkpoint/resume."""
    import tensorflow as tf

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_weights = ckpt_dir / "latest.weights.h5"
    best_model_path = ckpt_dir / "best_model.keras"
    state_path = ckpt_dir / "training_state.json"

    model = build_lstm_autoencoder(config)
    initial_epoch = 0
    prior_history: Dict[str, list] = {"loss": [], "val_loss": []}

    if resume and latest_weights.exists() and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        model.load_weights(latest_weights)
        initial_epoch = int(state.get("last_epoch", 0))
        prior_history = state.get("history", prior_history)
        print(f"Resuming LSTM Autoencoder training from epoch {initial_epoch}.")

    if initial_epoch >= config.epochs:
        print(f"Training already reached target epochs ({initial_epoch}/{config.epochs}).")
        return model, prior_history

    class _EpochStateCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch: int, logs: Optional[dict] = None) -> None:
            logs = logs or {}
            prior_history.setdefault("loss", []).append(float(logs.get("loss", 0.0)))
            prior_history.setdefault("val_loss", []).append(float(logs.get("val_loss", 0.0)))
            self.model.save_weights(latest_weights)
            state_path.write_text(
                json.dumps(
                    {"last_epoch": int(epoch + 1), "history": prior_history},
                    indent=2,
                ),
                encoding="utf-8",
            )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, config.patience // 2),
            min_lr=1e-5,
            verbose=1,
        ),
        _EpochStateCallback(),
    ]

    model.fit(
        X_train,
        X_train,
        validation_data=(X_val_normal, X_val_normal),
        epochs=config.epochs,
        initial_epoch=initial_epoch,
        batch_size=config.batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    if best_model_path.exists():
        model = tf.keras.models.load_model(best_model_path)

    return model, prior_history


def save_lstm_artifacts(
    model: Any,
    threshold: float,
    threshold_meta: Dict[str, Any],
    config: LSTMAutoencoderConfig,
    output_dir: Path,
) -> Path:
    """Save trained Keras model, threshold, and configuration to disk/Drive."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "lstm_autoencoder.keras")

    meta = {
        "threshold": float(threshold),
        "threshold_meta": threshold_meta,
        "config": asdict(config),
    }
    (out / "lstm_model_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return out


def load_lstm_artifacts(model_dir: Path) -> Tuple[Any, Dict[str, Any]]:
    """Load saved Keras model and metadata JSON."""
    import tensorflow as tf

    m_dir = Path(model_dir)
    model = tf.keras.models.load_model(m_dir / "lstm_autoencoder.keras")
    meta = json.loads((m_dir / "lstm_model_meta.json").read_text(encoding="utf-8"))
    return model, meta
