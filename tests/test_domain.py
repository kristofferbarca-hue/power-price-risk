"""Test the domain features on two constraints where we can work out the limits by hand."""

import pandas as pd
import pytest

from elpris.domain import PAIRS, time_step_features


def test_limits_of_two_constraints():
    areas = {area for pair in PAIRS for area in pair} | {"SE3", "NO2", "SE4"}
    rows = pd.DataFrame({f"ptdf_{area}": [0.0, 0.0] for area in sorted(areas)})
    rows["ram"] = [100.0, 300.0]
    rows["ptdf_DK1"] = [0.5, -0.2]
    rows["ptdf_SE3"] = [0.1, 0.3]

    features = time_step_features(rows)

    assert features["export_dk1"] == pytest.approx(
        100 / 0.5
    )  # the first constraint binds
    assert features["import_dk1"] == pytest.approx(
        300 / 0.2
    )  # only the second one is loaded
    # Selling from DK1 to SE3 loads the first constraint by 0.5 - 0.1 = 0.4
    assert features["trade_dk1_se3"] == pytest.approx(100 / 0.4)
    # Selling from SE3 to DK1 loads the second constraint by 0.3 + 0.2 = 0.5
    assert features["trade_se3_dk1"] == pytest.approx(300 / 0.5)
    assert features["constraints_dk1"] == 2
    assert features["min_ram_dk1"] == 100
    assert features["shared_dk1_se3"] == 2
    assert features["shared_dk1_no2"] == 0
