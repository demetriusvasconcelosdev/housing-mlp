import numpy as np
import pandas as pd

from .domain import targets, split_observations


def demo():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        rng.normal(size=(600, 8)),
        columns="longitude latitude housing_median_age total_rooms total_bedrooms population households median_income".split(),
    )
    score = df.eval(
        "250000+50000*median_income-20000*latitude+10000*total_rooms**2"
    ) + rng.normal(0, 2000, len(df))
    df["median_house_value"] = score
    return df


def load(path=None):
    df = pd.read_csv(path) if path else demo()
    return split_observations(df)
