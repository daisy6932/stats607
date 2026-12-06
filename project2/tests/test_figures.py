"""Verify the uncertainty calculation used in the label-sensitivity plot."""

import pandas as pd
import pytest

from src.figures import independent_power_difference


def test_independent_power_difference():
    """MCSEs of 0.03 and 0.04 give 0.05, with the iid-minus-fixed sign."""
    common = {"pi0": 0.8, "gamma": 0.001, "method": "bh_estimated", "metric": "power"}
    summary = pd.DataFrame([
        {**common, "mode": "fixed", "role": "primary", "mean": 0.10, "mcse": 0.03},
        {**common, "mode": "iid", "role": "sensitivity", "mean": 0.12, "mcse": 0.04},
    ])
    result = independent_power_difference(summary).iloc[0]
    assert result["mean"] == pytest.approx(0.02)
    assert result.mcse == pytest.approx(0.05)
