"""Input contract for housing-mlp."""

targets = ["median_house_value"]


def split_observations(df):
    missing = set(targets) - set(df.columns)
    if missing:
        raise ValueError(f"Missing labels: {sorted(missing)}")
    df = df.dropna(subset=targets).drop_duplicates()
    x = df.drop(columns=targets)
    if x.empty or len(x) < 5:
        raise ValueError("Supply at least five observations and one feature")
    y = df[targets] if len(targets) > 1 else df[targets[0]]
    return x, y
