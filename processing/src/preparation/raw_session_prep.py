import pandas as pd

from constants import MAX_NAME, MPU_NAME, BREATHING_NAME
from utils.session_io import load_session_raw_state, list_sessions, save_session_base_state


def prepare_all_sessions():
    for session_number in list_sessions():
        prepare_session(session_number)


def prepare_session(session_number: str) -> None:
    df_max, df_mpu, df_breathing = load_session_raw_state(session_number)

    df_max_clipped = clip_to_reference_t_pc_ms(df_max, df_breathing, "max_t_pc_ms")
    df_mpu_clipped = clip_to_reference_t_pc_ms(df_mpu, df_breathing, "mpu_t_pc_ms")

    first_time = min(df_max_clipped["max_t_ms"].iloc[0], df_mpu_clipped["mpu_t_ms"].iloc[0])
    df_max_clipped["t_s"] = ((df_max_clipped["max_t_ms"] - first_time) / 1000).round(6)
    df_mpu_clipped["t_s"] = ((df_mpu_clipped["mpu_t_ms"] - first_time) / 1000).round(6)

    save_session_base_state(df_max_clipped, session_number, MAX_NAME)
    save_session_base_state(df_mpu_clipped, session_number, MPU_NAME)
    save_session_base_state(df_breathing, session_number, BREATHING_NAME)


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
