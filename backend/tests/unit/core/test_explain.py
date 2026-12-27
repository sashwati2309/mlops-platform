"""Sampled Shapley values, checked where the right answer is known."""

from __future__ import annotations

from itertools import count

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from driftwise.core import explain as explain_module
from driftwise.core.explain import explain_row
from driftwise.core.training import ALGORITHMS, build_pipeline


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame({name: rng.normal(i, 1 + i, 60) for i, name in enumerate("abc")})


def test_linear_model_has_a_known_answer(frame: pd.DataFrame) -> None:
    """For a linear model an input's contribution is coefficient * (value - average value)."""
    weights = np.array([2.0, -3.0, 0.0])
    model = LinearRegression().fit(frame, frame.to_numpy() @ weights + 5)
    row = pd.DataFrame({"a": [4.0], "b": [-2.0], "c": [100.0]})
    result = explain_row(model.predict, row, frame.iloc[:50])  # 200 samples: every row 4 times
    expected = weights * (row.iloc[0] - frame.iloc[:50].mean())
    assert result.contributions == pytest.approx(expected.to_dict(), abs=1e-6)
    assert result.value == pytest.approx(2 * 4 + 3 * 2 + 5)
    assert result.n_samples == 200


def test_an_interaction_is_shared_equally() -> None:
    """f = a AND b, from all-zero rows to (1, 1): both inputs deserve half."""
    background = pd.DataFrame({"a": [0.0], "b": [0.0], "unused": [7.0]})
    row = pd.DataFrame({"a": [1.0], "b": [1.0], "unused": [9.0]})
    result = explain_row(lambda x: (x["a"] * x["b"]).to_numpy(), row, background)
    assert result.contributions == pytest.approx({"a": 0.5, "b": 0.5, "unused": 0.0})
    assert (result.base_value, result.value) == (0.0, 1.0)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_algorithm_adds_up_and_repeats(algorithm: str, frame: pd.DataFrame) -> None:
    model = build_pipeline(algorithm).fit(frame, (frame["a"] > 0).astype(int))

    def score(x: pd.DataFrame) -> np.ndarray:
        return np.asarray(model.predict_proba(x)[:, 1])

    result = explain_row(score, frame.iloc[[3]], frame)
    assert result.base_value + sum(result.contributions.values()) == pytest.approx(result.value)
    assert max(result.contributions, key=lambda k: abs(result.contributions[k])) == "a"
    assert explain_row(score, frame.iloc[[3]], frame) == result


@pytest.mark.parametrize("dtype", ["object", "category"])
def test_text_and_missing_inputs(dtype: str) -> None:
    background = pd.DataFrame(
        {"colour": ["red", "blue", None, "blue"] * 9, "size": [1.0, np.nan, 3.0] * 12}
    ).astype({"colour": dtype})
    model = make_pipeline(
        make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), ["colour"]), (SimpleImputer(), ["size"])
        ),
        LogisticRegression(),
    ).fit(background, (background["colour"] == "red").astype(int))

    def score(x: pd.DataFrame) -> np.ndarray:
        assert x.dtypes.equals(background.dtypes)
        return np.asarray(model.predict_proba(x)[:, 1])

    red = explain_row(score, background.iloc[[0]], background)
    assert red.contributions["colour"] > 5 * abs(red.contributions["size"])
    missing = pd.DataFrame({"colour": [None], "size": [np.nan]})
    result = explain_row(score, missing.astype(background.dtypes.to_dict()), background)
    assert result.base_value + sum(result.contributions.values()) == pytest.approx(result.value)


def test_the_cost_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    wide = pd.DataFrame(np.random.default_rng(0).normal(size=(30, 500))).rename(columns=str)
    sizes: list[int] = []

    def score(x: pd.DataFrame) -> np.ndarray:
        sizes.append(len(x))
        return x.sum(axis=1).to_numpy()

    monkeypatch.setattr(explain_module.time, "monotonic", lambda: 0.0)  # however slow the machine
    assert explain_row(score, wide.iloc[[0]], wide).n_samples == 20
    assert sum(sizes) <= explain_module.MAX_ROWS + 1
    assert max(sizes) <= explain_module.CHUNK_ROWS

    # A slow model: time is up after the first chunk, and the answer still adds up.
    clock = count(step=explain_module.TIME_LIMIT_SECONDS + 1)
    monkeypatch.setattr(explain_module.time, "monotonic", lambda: next(clock))
    result = explain_row(score, wide.iloc[[0]], wide)
    assert result.n_samples == 2
    assert result.base_value + sum(result.contributions.values()) == pytest.approx(result.value)


def test_one_input_gets_everything() -> None:
    frame = pd.DataFrame({"a": [1.0, 3.0]})
    result = explain_row(lambda x: x["a"].to_numpy(), pd.DataFrame({"a": [10.0]}), frame)
    assert result.contributions == pytest.approx({"a": 8.0})
