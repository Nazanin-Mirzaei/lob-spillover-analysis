
import pandas as pd


def calculate_imbalance(
    depth: pd.DataFrame,
    depth_levels: tuple[int, ...] = (1, 5, 10),
) -> pd.DataFrame:
    """
    Calculate bid-ask depth imbalance at selected levels.

    Imbalance = (Bid Depth - Ask Depth) /
                (Bid Depth + Ask Depth)

    Values range from -1 to 1 when total depth is positive.
    """

    if not depth_levels:
        raise ValueError("depth_levels cannot be empty.")

    if any(not isinstance(level, int) or level <= 0
           for level in depth_levels):
        raise ValueError("All depth levels must be positive integers.")

    if len(set(depth_levels)) != len(depth_levels):
        raise ValueError("depth_levels cannot contain duplicates.")

    result = pd.DataFrame(index=depth.index)

    if "time" in depth.columns:
        result["time"] = depth["time"]

    for level in depth_levels:
        bid_col = f"bid_depth_{level}"
        ask_col = f"ask_depth_{level}"

        missing = [
            col for col in (bid_col, ask_col)
            if col not in depth.columns
        ]

        if missing:
            raise ValueError(f"Missing depth columns: {missing}")

        total_depth = depth[bid_col] + depth[ask_col]

        result[f"imbalance_{level}"] = (
            (depth[bid_col] - depth[ask_col])
            / total_depth.where(total_depth != 0)
        )

    return result.reset_index(drop=True)
