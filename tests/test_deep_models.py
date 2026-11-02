"""Unit tests for deep sequence models (LSTM, PatchTST, iTransformer)."""

import numpy as np
import pandas as pd

from indiafints.models.deep_models import DeepVolatilityModel, SequenceDataset


def generate_synthetic_sequences(
    n: int = 150, n_features: int = 6
) -> tuple[pd.DataFrame, pd.Series]:
    np.random.seed(42)
    X_mat = np.random.normal(0, 1, size=(n, n_features))
    cols = [f"f_{i}" for i in range(n_features)]
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    X = pd.DataFrame(X_mat, index=dates, columns=cols)
    y = pd.Series(
        -2.5 + 0.2 * X["f_0"] + np.random.normal(0, 0.1, size=n), index=dates, name="target"
    )
    return X, y


def test_sequence_dataset():
    X_mat = np.ones((50, 4))
    y_vec = np.arange(50)
    dataset = SequenceDataset(X_mat, y_vec, lookback=10)

    assert len(dataset) == 41  # 50 - 10 + 1
    x_w, y_t = dataset[0]
    assert x_w.shape == (10, 4)
    assert y_t.item() == 9.0  # Index 9 target for first 10-length window


def test_lstm_model():
    X, y = generate_synthetic_sequences()
    model = DeepVolatilityModel(architecture="lstm", lookback=15, epochs=3, batch_size=16)
    model.fit(X, y)
    preds = model.predict(X)

    assert len(preds) == len(X)
    assert (preds > 0).all()
    params = model.get_params()
    assert params["architecture"] == "lstm"
    assert params["smearing_factor"] > 0.0


def test_patchtst_model():
    X, y = generate_synthetic_sequences()
    model = DeepVolatilityModel(architecture="patchtst", lookback=15, epochs=3, batch_size=16)
    model.fit(X, y)
    preds = model.predict(X)

    assert len(preds) == len(X)
    assert (preds > 0).all()
    params = model.get_params()
    assert params["architecture"] == "patchtst"


def test_itransformer_model():
    X, y = generate_synthetic_sequences()
    model = DeepVolatilityModel(architecture="itransformer", lookback=15, epochs=3, batch_size=16)
    model.fit(X, y)
    preds = model.predict(X)

    assert len(preds) == len(X)
    assert (preds > 0).all()
    params = model.get_params()
    assert params["architecture"] == "itransformer"
