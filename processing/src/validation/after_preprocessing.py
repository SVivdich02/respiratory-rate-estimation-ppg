import numpy as np
import pandas as pd

from constants import MAX_CHANNELS, MAX_NAME, MPU_CHANNELS, MPU_NAME, BREATHING_NAME
from preprocessing.config import MaxPreprocessingConfig, MpuPreprocessingConfig
from utils.session_io import list_sessions, load_session_pr_state, save_session_validation_report_with_step
from validation.config import get_max_after_pr_config, get_mpu_after_pr_config, MaxAfterPrConfig, MpuAfterPrConfig


def validate_after_preprocessing_all_sessions():
    # loop through all session folders in chronological order
    for session_number in list_sessions():
        validate_after_preprocessing_session(session_number)


# todo Sofia:
#  1) transfer column names (t_s, max_t_pc_ms, etc.) to the config
#  2) should we move the quality estimation from the preprocessing stage to here?
#  3) should we add more checks for breathing?
def validate_after_preprocessing_session(session_number: str):
    df_max_processed = load_session_pr_state(session_number, MAX_NAME)
    df_mpu_processed = load_session_pr_state(session_number, MPU_NAME)
    df_breathing_processed = load_session_pr_state(session_number, BREATHING_NAME)

    max_config = get_max_after_pr_config()
    mpu_config = get_mpu_after_pr_config()

    report = _validate_session(
        df_max_processed,
        df_mpu_processed,
        df_breathing_processed,
        max_config,
        mpu_config,
        session_number
    )
    save_session_validation_report_with_step(session_number, report, "after_preprocessing")


def _validate_session(
        df_max_processed: pd.DataFrame,
        df_mpu_processed: pd.DataFrame,
        df_breathing_processed: pd.DataFrame,
        max_config: MaxAfterPrConfig,
        mpu_config: MpuAfterPrConfig,
        session_number: str
):
    max_report = _validate_max(df_max_processed, max_config)
    mpu_report = _validate_mpu(df_mpu_processed, mpu_config)
    breathing_report = _validate_breathing(df_breathing_processed)

    row_counts_and_index_report = _check_row_counts_and_index(
        df_max_processed,
        df_mpu_processed,
        df_breathing_processed
    )

    t_s_checks = [
        row_counts_and_index_report["status"],
        max_report["t_s"]["status"],
        mpu_report["t_s"]["status"],
        breathing_report["t_s"]["status"]
    ]
    is_available_t_s_check = False if "FAIL" in t_s_checks else True

    t_pc_ms_checks = [
        row_counts_and_index_report["status"],
        mpu_report["mpu_t_pc_ms"]["status"],
        breathing_report["t_pc_ms"]["status"]
    ]
    is_available_t_pc_ms_check = False if "FAIL" in t_pc_ms_checks else True

    t_s_report = _check_t_s_exact_match_if_available(
        is_available_t_s_check,
        df_max_processed,
        df_mpu_processed,
        df_breathing_processed
    )

    t_pc_ms_report = _check_t_pc_ms_exact_match_if_available(
        is_available_t_pc_ms_check,
        df_mpu_processed,
        df_breathing_processed
    )

    checks = [
        max_report["status"], mpu_report["status"], breathing_report["status"],
        row_counts_and_index_report["status"], t_s_report["status"], t_pc_ms_report["status"]
    ]
    overall = "FAIL" if "FAIL" in checks else "PASS"

    return {
        "session": str(session_number),
        "status": overall,
        "max30102": max_report,
        "mpu6050": mpu_report,
        "breathing_data": breathing_report,
        "row_counts_and_index_exact_match": row_counts_and_index_report,
        "t_s_exact_match": t_s_report,
        "t_pc_ms_exact_match": t_pc_ms_report,
    }


def _check_t_pc_ms_exact_match_if_available(
    is_available_t_pc_ms_check: bool,
    df_mpu: pd.DataFrame,
    df_breathing: pd.DataFrame
):
    if not is_available_t_pc_ms_check:
        return {
            "status": "FAIL",
            "reason": "Cannot compare 'mpu_t_pc_ms' in df_mpu_processed with 't_pc_ms' in df_breathing_processed"
        }

    mpu_t_pc_ms = df_mpu["mpu_t_pc_ms"].to_numpy(dtype=float)
    t_pc_ms = df_breathing["t_pc_ms"].to_numpy(dtype=float)

    if np.array_equal(mpu_t_pc_ms, t_pc_ms):
        return {
            "status": "PASS",
            "info": "df_mpu_processed column 'mpu_t_pc_ms' matches df_breathing_processed column 't_pc_ms'"
        }

    return {
        "status": "FAIL",
        "reason": "Mismatch between df_mpu_processed column 'mpu_t_pc_ms' and df_breathing_processed column 't_pc_ms'"
    }


def _check_time_column_quality(df: pd.DataFrame, column_name: str):
    if column_name not in df.columns:
        return {
            "status": "FAIL",
            "reason": f"Column '{column_name}' does not exist",
        }

    arr = df[column_name].to_numpy(dtype=float)

    if len(arr) < 2:
        return {"status": "FAIL", "reason": "less_than_2_samples"}

    violations: list[str] = []

    if np.isnan(arr).any():
        violations.append("contains NaN values")

    if not np.isfinite(arr).all():
        violations.append("contains inf values")

    diffs = np.diff(arr)
    if (diffs <= 0).any():
        violations.append("is not strictly increasing")

    if violations:
        combined_str = ",".join(violations)
        return {
            "status": "FAIL",
            "reason": f"'{column_name}': {combined_str}",
        }

    return {
        "status": "PASS",
        "info": f"'{column_name}' does not contain NaN or inf values and is strictly increasing"
    }


def _check_row_counts_and_index(
    df_max: pd.DataFrame,
    df_mpu: pd.DataFrame,
    df_breathing: pd.DataFrame,
):
    dfs = {"df_max": df_max, "df_mpu": df_mpu, "df_breathing": df_breathing}
    counts = {k: len(v) for k, v in dfs.items()}

    if any(n == 0 for n in counts.values()):
        return {"status": "FAIL", "reason": f"No data: {counts}"}

    if len(set(counts.values())) != 1:
        return {"status": "FAIL", "reason": f"Row counts do not match: {counts}"}

    n = len(df_max)
    expected = pd.RangeIndex(0, n, 1)
    violations: list[str] = []
    for name, df in dfs.items():
        if not df.index.equals(expected):
            violations.append(name)

    if violations:
        combined_str = ",".join(violations)
        return {
            "status": "FAIL",
            "reason": f"Index is not RangeIndex(0, {n}, 1): {combined_str}",
        }

    return {"status": "PASS", "row_count": n}


def _check_t_s_exact_match_if_available(
    is_available_t_s_check: bool,
    df_max: pd.DataFrame,
    df_mpu: pd.DataFrame,
    df_breathing: pd.DataFrame
):
    if not is_available_t_s_check:
        return {
            "status": "FAIL",
            "reason": "Cannot compare 't_s' across all dataframes (max, mpu, and breathing)"
        }

    t_s_max = df_max["t_s"].to_numpy(dtype=float)
    t_s_mpu = df_mpu["t_s"].to_numpy(dtype=float)
    t_s_breathing = df_breathing["t_s"].to_numpy(dtype=float)

    eq_max_mpu = np.array_equal(t_s_max, t_s_mpu)
    eq_max_breathing = np.array_equal(t_s_max, t_s_breathing)
    eq_mpu_breathing = np.array_equal(t_s_mpu, t_s_breathing)

    if eq_max_mpu and eq_max_breathing and eq_mpu_breathing:
        return {
            "status": "PASS",
            "info": "The values in 't_s' column are the same across all dataframes (max, mpu, breathing)"
        }

    matches: list[str] = []
    if eq_max_mpu:
        matches.append("max and mpu")
    if eq_max_breathing:
        matches.append("max and breathing")
    if eq_mpu_breathing:
        matches.append("mpu and breathing")

    if not matches:
        reason = "No matches found"
    else:
        reason = f"Only {','.join(matches)} match"

    return {"status": "FAIL", "reason": reason}


def _validate_max(
        df_processed: pd.DataFrame,
        config: MaxAfterPrConfig,
):
    # params
    mean_quality_threshold = config.mean_quality_threshold
    methods: list[str] = MaxPreprocessingConfig().estimate_quality.methods

    # validation checks
    quality = _validate_quality(df_processed, MAX_CHANNELS, methods, mean_quality_threshold)
    t_s_check = _check_time_column_quality(df_processed, "t_s")
    max_t_pc_ms_check = _check_time_column_quality(df_processed, "max_t_pc_ms")

    checks = [quality["status"], t_s_check["status"], max_t_pc_ms_check["status"]]
    overall = "FAIL" if "FAIL" in checks else "PASS"

    return {
        "status": overall,
        "signal_quality": quality,
        "t_s": t_s_check,
        "max_t_pc_ms": max_t_pc_ms_check,
    }


def _validate_mpu(
        df_processed: pd.DataFrame,
        config: MpuAfterPrConfig,
):
    # params
    mean_quality_threshold = config.mean_quality_threshold
    methods: list[str] = MpuPreprocessingConfig().estimate_quality.methods

    # validation checks
    quality = _validate_quality(df_processed, MPU_CHANNELS, methods, mean_quality_threshold)
    t_s_check = _check_time_column_quality(df_processed, "t_s")
    mpu_t_pc_ms_check = _check_time_column_quality(df_processed, "mpu_t_pc_ms")

    checks = [quality["status"], t_s_check["status"], mpu_t_pc_ms_check["status"]]
    overall = "FAIL" if "FAIL" in checks else "PASS"

    return {
        "status": overall,
        "signal_quality": quality,
        "t_s": t_s_check,
        "mpu_t_pc_ms": mpu_t_pc_ms_check,
    }


def _validate_breathing(
        df_processed: pd.DataFrame
):
    t_s_check = _check_time_column_quality(df_processed, "t_s")
    t_pc_ms_check = _check_time_column_quality(df_processed, "t_pc_ms")

    checks = [t_s_check["status"], t_pc_ms_check["status"]]
    overall = "FAIL" if "FAIL" in checks else "PASS"

    return {
        "status": overall,
        "t_s": t_s_check,
        "t_pc_ms": t_pc_ms_check,
    }


def _validate_quality(
        df: pd.DataFrame,
        channels: list[str],
        methods: list[str],
        mean_quality_threshold: float
):
    channel_reports = {}
    has_issues = False

    for channel in channels:
        for method in methods:
            mean_value = df[f"{channel}_quality_{method}"].mean()
            std_value  = df[f"{channel}_quality_{method}"].std()

            status = "FAIL" if mean_value < mean_quality_threshold else "PASS"
            if status == "FAIL":
                has_issues = True

            channel_reports[f"{channel}_{method}"] = {
                "channel": channel,
                "method": method,
                "status": status,
                "mean_value": mean_value,
                "std_value": std_value,
            }

    return {
            "status": "FAIL" if has_issues else "PASS",
            "channels": channel_reports,
    }
