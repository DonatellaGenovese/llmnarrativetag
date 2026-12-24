"""Raw observable inputs shared by surrogate fitting and inference."""
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


def impute_observables(df: pd.DataFrame, cols: Sequence[str],
                       medians: Mapping[str, float]) -> pd.DataFrame:
    """Return a copy in model order. Only training data may supply medians."""
    values = df[list(cols)].to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    for i, name in enumerate(cols):
        missing = ~np.isfinite(values[:, i])
        if missing.any():
            if name not in medians or not np.isfinite(medians[name]):
                raise ValueError(f"No finite training median for {name}")
            values[missing, i] = medians[name]
    return pd.DataFrame(values, columns=cols, index=df.index)
