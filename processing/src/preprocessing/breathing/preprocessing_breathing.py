import numpy as np
import pandas as pd

from constants import BREATHING_CHANNELS_INTERP
from preprocessing.common import trim_edges
from preprocessing.config import TrimEdgesFilterConfig, get_breathing_data_preprocessing_config
from utils.session_io import save_breathing_intervals


def preprocess_breathing_session(
        df_breathing: pd.DataFrame,
        df_mpu: pd.DataFrame,
        session_number: str,
        time_column: str,
        target_fs: float
) -> pd.DataFrame:
    # params
    config = get_breathing_data_preprocessing_config()
    trim_edges_config: TrimEdgesFilterConfig = config.trim_edges_filter

    intervals = _build_and_save_original_intervals(df_breathing, session_number)

    df_breathing_processed = _interpolate_onto_target_grid(
        df_breathing,
        "t_pc_ms",
        df_mpu,
        "mpu_t_pc_ms",
        BREATHING_CHANNELS_INTERP
    )

    df_breathing_processed = _add_labels_and_peaks(df_breathing_processed, intervals)
    df_breathing_processed = _add_time_column(df_breathing_processed, df_mpu, time_column)
    df_breathing_processed = trim_edges(df_breathing_processed, target_fs, trim_edges_config)

    return df_breathing_processed


def _build_and_save_original_intervals(df: pd.DataFrame, session_number: str) -> list[dict]:
    t_values = pd.to_numeric(df["t_pc_ms"], errors="coerce").to_numpy(dtype=float)
    blocks = df["block_type"].astype(str).to_numpy()
    labels = df["sub_label"].astype(str).to_numpy()

    # looking for where the pair (block_type, sub_label) changes
    raw_chunks: list[dict] = []
    run_start_idx = 0
    for i in range(1, len(df)):
        if blocks[i] != blocks[run_start_idx] or labels[i] != labels[run_start_idx]:
            raw_chunks.append({
                "start_idx": run_start_idx,
                "end_idx": i - 1,
                "block_type": blocks[run_start_idx],
                "sub_label": labels[run_start_idx],
            })
            run_start_idx = i
    raw_chunks.append({
        "start_idx": run_start_idx,
        "end_idx": len(df) - 1,
        "block_type": blocks[run_start_idx],
        "sub_label": labels[run_start_idx],
    })

    # aligning boundaries
    intervals: list[dict] = []
    session_start_ms = float(t_values[0])
    session_end_ms = float(t_values[-1])

    for k, ch in enumerate(raw_chunks):
        start_ms = session_start_ms if k == 0 else intervals[-1]["end_ms"]
        if k < len(raw_chunks) - 1:
            next_first_t = float(t_values[raw_chunks[k + 1]["start_idx"]])
            curr_last_t = float(t_values[ch["end_idx"]])
            end_ms = 0.5 * (curr_last_t + next_first_t)
        else:
            end_ms = session_end_ms

        intervals.append({
            "start_ms": round(start_ms, 3),
            "end_ms": round(end_ms, 3),
            "block_type": ch["block_type"],
            "sub_label": ch["sub_label"],
        })

    save_breathing_intervals(session_number, intervals)
    return intervals


def _interpolate_onto_target_grid(
    df_breathing: pd.DataFrame,
    t_column: str,
    df_target_grid: pd.DataFrame,
    column_target_grid: str,
    channels: list[str]
) -> pd.DataFrame:
    t_uniform = df_target_grid[column_target_grid].to_numpy(dtype=float)

    df_uniform = pd.DataFrame({t_column: t_uniform})

    for channel in channels:
        df_uniform[channel] = np.interp(t_uniform, df_breathing[t_column], df_breathing[channel])

    return df_uniform


def _add_labels_and_peaks(
    df_interp: pd.DataFrame,
    intervals: list[dict],
) -> pd.DataFrame:
    df = df_interp.copy()

    starts = np.array([float(seg["start_ms"]) for seg in intervals], dtype=float)
    block_types = [str(seg["block_type"]) for seg in intervals]
    sub_labels = [str(seg["sub_label"]) for seg in intervals]

    t_ms = pd.to_numeric(df["t_pc_ms"]).to_numpy(dtype=float)
    idx = np.searchsorted(starts, t_ms, side="right") - 1
    idx = np.clip(idx, 0, len(intervals) - 1)

    df["block_type"] = np.asarray(block_types, dtype=str)[idx]
    df["sub_label"] = np.asarray(sub_labels, dtype=str)[idx]

    # we identify peaks by the change in the sign of derivative from + to -
    dy = pd.to_numeric(df["derivative"]).to_numpy(dtype=float)
    peaks = np.zeros(len(df), dtype=int)

    last_nonzero_sign = 0
    for i in range(len(dy)):
        val = dy[i]
        if val == 0.0:
            continue
        curr_sign = 1 if val > 0.0 else -1
        if last_nonzero_sign == 1 and curr_sign == -1:
            peaks[i] = 1
        last_nonzero_sign = curr_sign

    df["peak"] = peaks
    return df


def _add_time_column(
        df_breathing: pd.DataFrame,
        df_mpu: pd.DataFrame,
        time_column: str,
) -> pd.DataFrame:
    if time_column in df_breathing.columns:
        raise ValueError(f"Column {time_column} already exists in df_breathing")

    if len(df_breathing) != len(df_mpu):
        raise ValueError(
            f"Different number of rows: {len(df_breathing)} (df_breathing) != {len(df_mpu)} (df_mpu)"
        )

    breathing_t_pc_ms = df_breathing["t_pc_ms"].to_numpy(dtype=float)
    mpu_t_pc_ms = df_mpu["mpu_t_pc_ms"].to_numpy(dtype=float)
    if not np.allclose(breathing_t_pc_ms, mpu_t_pc_ms, rtol=0.0, atol=1e-6):
        raise ValueError(f"df_breathing.t_pc_ms and df_mpu.mpu_t_pc_ms are not equal")

    df_mpu_merge = df_mpu[[time_column, "mpu_t_pc_ms"]].drop_duplicates(subset="mpu_t_pc_ms")
    if len(df_mpu) != len(df_mpu_merge):
        raise ValueError("There are duplicates in df_mpu.mpu_t_pc_ms")

    df_breathing = df_breathing.merge(
        df_mpu_merge,
        left_on="t_pc_ms",
        right_on="mpu_t_pc_ms",
        how="left",
        validate="one_to_one"
    )
    df_breathing = df_breathing.drop(columns=["mpu_t_pc_ms"])

    if not np.allclose(
            df_breathing[time_column].to_numpy(dtype=float),
            df_mpu[time_column].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-6
    ):
        raise ValueError(f"df_breathing.{time_column} and df_mpu.{time_column} are not equal after merging")

    return df_breathing
