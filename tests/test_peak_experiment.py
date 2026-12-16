"""Test how the errors in the price peaks are measured."""

import pytest
from test_models import make_rows

from elpris.peak_experiment import peak_errors


def test_peak_errors_keep_the_sign_of_the_bias():
    table = peak_errors(make_rows(2), ["model"])

    assert table.loc["model", ("bias in peaks", "DK1")] == pytest.approx(-20 / 6)
    assert table.loc["model", ("MAE", "DK1")] == pytest.approx(20 / 24)
    assert table.loc["model", ("MAE", "DK2")] == 0
