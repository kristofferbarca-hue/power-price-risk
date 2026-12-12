"""Features from the flow-based domain: how much the Danish areas can trade tomorrow.

Every non-redundant constraint says that PTDF x net positions <= RAM. The features are
computed from PTDF and RAM alone, which JAO publishes before the auction.
"""

from pathlib import Path

import numpy as np
import pandas as pd

MIN_PTDF = 0.01  # smaller PTDFs would give almost unlimited and noisy limits
SIGNIFICANT = (
    0.05  # a constraint matters for an area if its PTDF is at least this large
)
AREAS = ["DK1", "DK2"]
COMPETITORS = {"DK1": ["SE3", "NO2", "DK2"], "DK2": ["SE4", "SE3", "DK1"]}
# Trade between two areas, or between an area and the HVDC link to Germany or the Netherlands
PAIRS = [
    ("DK1", "SE3"),
    ("DK1", "NO2"),
    ("DK1", "DK2"),
    ("DK2", "SE4"),
    ("DK1", "DK1_DE"),
    ("DK2", "DK2_KO"),
    ("DK1", "DK1_CO"),
]


def largest_trade(ram: np.ndarray, ptdf: np.ndarray) -> float:
    """How far we can move in a direction before a constraint binds: the smallest RAM / PTDF."""
    loaded = ptdf > MIN_PTDF
    return float(np.min(ram[loaded] / ptdf[loaded])) if loaded.any() else np.nan


def time_step_features(rows: pd.DataFrame) -> dict:
    """All features for the constraints of one time step."""
    ram = rows["ram"].to_numpy()
    ptdf = {
        column[5:]: rows[column].to_numpy()
        for column in rows
        if column.startswith("ptdf_")
    }
    features = {}

    for area in AREAS:
        # With the other areas unchanged, as one area exports or imports more
        features[f"export_{area}"] = largest_trade(ram, ptdf[area])
        features[f"import_{area}"] = largest_trade(ram, -ptdf[area])

        matters = np.abs(ptdf[area]) >= SIGNIFICANT
        features[f"constraints_{area}"] = int(matters.sum())
        features[f"min_ram_{area}"] = (
            float(ram[matters].min()) if matters.any() else np.nan
        )
        for other in COMPETITORS[area]:
            # Constraints that both areas load compete for the same capacity
            shared = matters & (np.abs(ptdf[other]) >= SIGNIFICANT)
            features[f"shared_{area}_{other}"] = int(shared.sum())

    for seller, buyer in PAIRS:
        # Selling from one area to another changes the flows by the difference of their PTDFs
        difference = ptdf[seller] - ptdf[buyer]
        features[f"trade_{seller}_{buyer}"] = largest_trade(ram, difference)
        features[f"trade_{buyer}_{seller}"] = largest_trade(ram, -difference)

    return {name.lower(): value for name, value in features.items()}


def domain_features(path: Path) -> pd.DataFrame:
    """Hourly features for one downloaded day, averaged over the quarters of each hour."""
    rows = pd.read_csv(path)
    steps = rows.groupby("dateTimeUtc").apply(time_step_features, include_groups=False)
    features = pd.DataFrame(steps.tolist(), index=steps.index)
    hour = features.index.str[:13] + ":00:00"
    return features.groupby(hour).mean().rename_axis("hour_utc").reset_index()
