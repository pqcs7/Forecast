"""LSTM model definition and training loop."""

import os

# Must be set before TensorFlow is imported to silence its start-up logs.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from tensorflow.keras import layers, models  # noqa: E402
from tensorflow.keras.callbacks import EarlyStopping  # noqa: E402


def build_model(input_shape):
    """Build a two-layer LSTM that predicts the next row of features.

    Args:
        input_shape: ``(look_back, n_features)``.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(64, return_sequences=True),
        layers.BatchNormalization(),
        layers.LSTM(32, return_sequences=False),
        layers.BatchNormalization(),
        layers.Dense(16, activation="relu"),
        layers.Dense(input_shape[1]),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_model(
    x_train,
    y_train,
    x_val=None,
    y_val=None,
    epochs=40,
    batch_size=32,
    patience=8,
):
    """Train the model with early stopping.

    Early stopping monitors the validation loss when validation data is
    given and the training loss otherwise.

    Returns:
        ``(model, history)``.
    """
    model = build_model(x_train.shape[1:])
    has_validation = x_val is not None and len(x_val) > 0
    early_stop = EarlyStopping(
        monitor="val_loss" if has_validation else "loss",
        patience=patience,
        restore_best_weights=True,
    )
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val) if has_validation else None,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=0,
    )
    return model, history
