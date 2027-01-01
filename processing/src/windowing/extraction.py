import warnings

import numpy as np
import pandas as pd
import neurokit2 as nk

from constants import MAX_NAME, MPU_NAME, BREATHING_NAME
from utils.session_io import load_session_pr_state, save_window
from windowing.config import get_windowing_config


def extract_windows(session_number: str) -> None:
    df_max_processed, df_mpu_processed, df_breathing_processed = load_session_pr_state(session_number)

    config = get_windowing_config()
    fs = config.fs
    window_length_s = config.window_length_s
    window_overlap_percent = config.window_overlap_percent
    time_column = config.time_column
    max_diff = config.mpu_breathing_max_diff
    max_config = config.max_config
    mpu_config = config.mpu_config
    breathing_config = config.breathing_config

    t_series = df_max_processed[time_column]
    t_values = t_series.to_numpy(dtype=float)
    n_total = len(t_values)

    win_samples = window_length_s * fs
    step_samples = max(1, int(round(win_samples * (1.0 - window_overlap_percent))))

    max_selected = _select_channels(df_max_processed, max_config.channels_for_saving, MAX_NAME, time_column)
    mpu_selected = _select_channels(df_mpu_processed, mpu_config.channels_for_saving, MPU_NAME, time_column)
    breathing_selected = _select_channels(df_breathing_processed, breathing_config.channels_for_saving, BREATHING_NAME, time_column)

    valid_count = 0
    invalid_count = 0
    idx = 0
    for start_idx in range(0, n_total - win_samples, step_samples):
        end_idx = start_idx + win_samples
        sl = slice(start_idx, end_idx + 1) # both boundaries are included

        df_window = pd.concat(
            [
                t_series.iloc[sl].reset_index(drop=True).rename(time_column),
                max_selected.iloc[sl].reset_index(drop=True),
                mpu_selected.iloc[sl].reset_index(drop=True),
                breathing_selected.iloc[sl].reset_index(drop=True)
            ],
            axis=1,
        )

        duration = float(df_window[time_column].iloc[-1] - df_window[time_column].iloc[0])
        if abs(duration - window_length_s) > 1e-6:
            raise ValueError(
                f"Window [{start_idx}:{end_idx}] has a duration of [{duration:.6f}] s instead of [{window_length_s:.6f}] s"
            )

        window_id = f"{idx}_{start_idx}_{end_idx}_{t_values[start_idx]:.0f}_{t_values[end_idx]:.0f}"

        is_valid, out = _validate_window(df_window, window_id, fs, max_diff)
        save_window(session_number, window_id, is_valid, out)
        if is_valid:
            valid_count += 1
        else:
            invalid_count += 1

        idx += 1

    total_count = valid_count + invalid_count
    valid_percent = (valid_count / total_count * 100.0) if total_count > 0 else 0.0
    print(f"Total number of windows: {total_count}, valid: {valid_count}, invalid: {invalid_count}, valid percent: {valid_percent}")


def _select_channels(
        df: pd.DataFrame,
        channels: list[str],
        channel_name: str,
        time_column: str,
):
    missing = [c for c in channels if c not in df.columns]
    if missing:
        raise KeyError(f"{channel_name}: Missing columns {missing}")
    columns = [c for c in channels if c != time_column]
    return df[columns].reset_index(drop=True)


def _validate_window(df: pd.DataFrame, window_id: str, fs: int, max_diff: int) -> tuple[bool, pd.DataFrame]:
    is_valid_block_type = _check_block_type(df, window_id)
    if not is_valid_block_type:
        return False, df

    is_valid_reference, out = _check_mpu_and_breathing_references(df, window_id, fs, max_diff)
    return is_valid_reference, out


def _check_block_type(df: pd.DataFrame, window_id: str) -> bool:
    is_valid = not df.empty and "block_type" in df.columns and bool((df["block_type"] == "task").all())
    if not is_valid:
        print(f"Window [{window_id}] has invalid block type")
    return is_valid


def _check_mpu_and_breathing_references(
        df: pd.DataFrame,
        window_id: str,
        fs: int,
        max_diff: int
) -> tuple[bool, pd.DataFrame]:
    out = df.copy()

    peak_sum = int((out["peak"] == 1).sum())
    out["reference_breathing_guide"] = peak_sum

    a_z_values = out["a_z"].to_numpy(dtype=float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            info = nk.rsp_findpeaks(a_z_values, sampling_rate=fs)
    except Exception:
        print(f"Window [{window_id}] rsp_findpeaks error")
        out["reference_mpu"] = 0
        return False, out

    peaks = np.asarray(info.get("RSP_Peaks", []), dtype=int)
    troughs = np.asarray(info.get("RSP_Troughs", []), dtype=int)

    peaks = peaks[(peaks >= 0) & (peaks < len(a_z_values))]
    troughs = troughs[(troughs >= 0) & (troughs < len(a_z_values))]

    mpu_count = len(peaks)
    out["reference_mpu"] = mpu_count

    diff = abs(peak_sum - mpu_count)
    is_valid = diff <= max_diff
    if not is_valid:
        print(f"Window [{window_id}] has invalid reference mpu, diff={diff}")
    return is_valid, out
