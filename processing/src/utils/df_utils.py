import pandas as pd


def clip_to_reference_t_pc_ms(
        df_target: pd.DataFrame,
        df_ref: pd.DataFrame,
        column: str,
) -> pd.DataFrame:
    ref_t = pd.to_numeric(df_ref["t_pc_ms"], errors="coerce").dropna()
    if ref_t.empty:
        raise ValueError("No data")

    t_min = float(ref_t.min())
    t_max = float(ref_t.max())

    target_t = pd.to_numeric(df_target[column], errors="coerce")
    mask = target_t.between(t_min, t_max, inclusive="both")

    clipped = df_target.loc[mask].copy()
    clipped = clipped.reset_index(drop=True)

    return clipped
