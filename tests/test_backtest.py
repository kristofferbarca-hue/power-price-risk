"""Test the VaR backtest on numbers where we know the answer."""

import pandas as pd
import pytest

from elpris.backtest import filtered_var, kupiec_p_value, rolling_var


def test_var_does_not_use_the_loss_of_the_same_day():
    losses = pd.Series([1.0, 2.0, 3.0, 1000.0])

    var = rolling_var(losses, level=0.5, window=3)

    # The last day uses the median of 1, 2 and 3. Its own loss of 1000 must not count.
    assert var.isna().tolist() == [True, True, True, False]
    assert var.iloc[3] == 2


def test_kupiec_p_value():
    # 5 of 100 days is exactly what a 95% VaR promises. 10 of 100 is too many:
    # 2 x (10 ln(0.10 / 0.05) + 90 ln(0.90 / 0.95)) = 4.13, which gives p = 0.042.
    assert kupiec_p_value(5, 100, 0.95) == pytest.approx(1)
    assert kupiec_p_value(10, 100, 0.95) == pytest.approx(0.042, abs=0.001)
    assert kupiec_p_value(0, 100, 0.95) == pytest.approx(0.0014, abs=0.0001)


def test_filtered_var_does_not_use_the_loss_of_the_same_day():
    losses = pd.Series([1.0, -1.0] * 10 + [5.0])
    changed = losses.copy()
    changed.iloc[-1] = 1000.0

    var = filtered_var(losses, level=0.9, window=10)
    assert var.iloc[-1] == filtered_var(changed, level=0.9, window=10).iloc[-1]
    assert var.iloc[-1] > 0
