"""Tests for drift and promotion helpers (synthetic data, no CSV needed)."""

import numpy as np
import pandas as pd

from src.tiffin.monitor import mae_by_group, psi, psi_table, should_promote


def test_psi_same_data_is_near_zero():
    x = np.random.default_rng(0).normal(0, 1, 500)
    assert psi(x, x) < 1e-6


def test_psi_shifted_data_is_large():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(0, 1, 500), rng.normal(3, 1, 500)) > 0.25


def test_psi_ignores_missing_values():
    x = pd.Series([1.0, 2.0, 3.0, np.nan] * 50)
    assert psi(x, x) < 1e-6


def test_psi_table_finds_the_shifted_column():
    rng = np.random.default_rng(1)
    train = pd.DataFrame({"a": rng.normal(0, 1, 400), "b": rng.normal(0, 1, 400)})
    later = pd.DataFrame({"a": rng.normal(0, 1, 400), "b": rng.normal(4, 1, 400)})
    table = psi_table(train, later, ["a", "b"])
    assert max(table, key=table.get) == "b"


def test_mae_by_group():
    df = pd.DataFrame({"zone": ["A", "A", "B"], "y": [10.0, 20.0, 30.0]})
    out = mae_by_group(df, [12.0, 18.0, 40.0], "zone", "y")
    assert out == {"A": 2.0, "B": 10.0}


def test_promotion_rule_needs_12_percent():
    assert should_promote(10.0, 8.8) is True      # exactly 12% lower
    assert should_promote(10.0, 8.9) is False     # only 11% lower
    assert should_promote(10.0, 12.0) is False    # worse
