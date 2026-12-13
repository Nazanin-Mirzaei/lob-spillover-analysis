from collections.abc import Mapping

import numpy as np
import pandas as pd


def validate_model_inputs(
    model_inputs: Mapping[str, Mapping[int, pd.DataFrame]],
    reference_index: pd.Index | None = None,
) -> pd.DataFrame:
    """
    Validate synchronized model input datasets.
    """
    results = []

    for side, levels in model_inputs.items():
        for level, df in levels.items():
            if not isinstance(df, pd.DataFrame):
                raise TypeError(
                    f"{side} level {level} must be a pandas DataFrame."
                )

            if df.empty or df.shape[1] == 0:
                all_finite = False
                all_positive = False
            else:
                try:
                    values = df.to_numpy(dtype=float)
                    all_finite = bool(np.isfinite(values).all())
                    all_positive = bool((values > 0).all())
                except (TypeError, ValueError):
                    all_finite = False
                    all_positive = False

            results.append({
                "side": side,
                "level": level,
                "observations": len(df),
                "columns": len(df.columns),
                "missing_values": int(df.isna().sum().sum()),
                "duplicate_timestamps": int(df.index.duplicated().sum()),
                "all_finite": all_finite,
                "all_positive": all_positive,
                "same_index_as_reference": (
                    bool(df.index.equals(reference_index))
                    if reference_index is not None
                    else None
                ),
            })

    return pd.DataFrame(results)
