"""Optional experiment with the full flow-based domain: python -m elpris.domain_experiment

Model D is model C plus features computed from the PTDFs and RAMs of the non-redundant
constraints. The first run downloads about 75 MB from JAO, which takes about an hour.
Later runs only download the new days. Run elpris.build first.
"""

from datetime import date, timedelta

import pandas as pd

from elpris.baseline import TEST_END, TEST_START
from elpris.database import query
from elpris.domain import domain_features
from elpris.jao import DOMAIN_DIR, GO_LIVE, update_domain
from elpris.models import (
    CALENDAR,
    FLOW_BASED,
    NEIGHBOURS,
    PRICES,
    TREE_GROUPS,
    WEATHER,
    make_lightgbm,
    walk_forward,
)

if __name__ == "__main__":
    update_domain(GO_LIVE, str(date.today() + timedelta(days=2)))
    days = sorted(DOMAIN_DIR.glob("*.csv.gz"))
    domain = pd.concat(domain_features(path) for path in days)
    features = [column for column in domain.columns if column != "hour_utc"]

    # The same hours as in elpris.models
    data = query("SELECT * FROM features").merge(domain, on="hour_utc", how="left")
    data = data.dropna(subset=CALENDAR + PRICES + WEATHER + NEIGHBOURS)
    test = data[(data["hour_dk"] >= TEST_START) & (data["hour_dk"] < TEST_END)]

    model_c = ["hour"] + CALENDAR + PRICES + NEIGHBOURS + FLOW_BASED
    results = test[["area", "price_eur"]].copy()
    for name, columns in {
        "lightgbm_c": model_c,
        "lightgbm_d": model_c + features,
    }.items():
        print(f"Training {name}")
        results[name] = walk_forward(
            data, make_lightgbm, columns, TREE_GROUPS, TEST_START, TEST_END
        )

    error = (
        results[["lightgbm_c", "lightgbm_d"]].sub(results["price_eur"], axis=0).abs()
    )
    print(f"\nMAE from {TEST_START} to {TEST_END}, EUR/MWh")
    print(error.groupby(results["area"]).mean().round(2).to_string())
