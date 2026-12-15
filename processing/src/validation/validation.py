import pandas as pd

from constants import MAX_CHANNELS, MAX_NAME, MPU_CHANNELS, MPU_NAME
from preprocessing.config import MaxPreprocessingConfig, MpuPreprocessingConfig
from utils.session_io import list_sessions, load_session, load_session_parquet, save_session_validation_report
from validation.config import get_max_mpu_validation_config, MaxMpuValidationConfig, BreathingValidationConfig, \
    get_breathing_validation_config


def validate_all_sessions():
    # loop through all session folders in chronological order
    for session_number in list_sessions():
        validate_session(session_number)


def validate_session(session_number: str):
    df_max, df_mpu, df_breathing_data = load_session(session_number)
    df_max_processed = load_session_parquet(session_number, MAX_NAME)
    df_mpu_processed = load_session_parquet(session_number, MPU_NAME)

    max_mpu_config = get_max_mpu_validation_config()
    breathing_config = get_breathing_validation_config()

    report = _validate_session(
        df_max,
        df_mpu,
        df_max_processed,
        df_mpu_processed,
        df_breathing_data,
        max_mpu_config,
        breathing_config,
        session_number
    )
    save_session_validation_report(session_number, report)


def _validate_session(
        df_max: pd.DataFrame,
        df_mpu: pd.DataFrame,
        df_max_processed: pd.DataFrame,
        df_mpu_processed: pd.DataFrame,
        df_breathing_data: pd.DataFrame,
        max_mpu_config: MaxMpuValidationConfig,
        breathing_config: BreathingValidationConfig,
        session_number: str
):
    max_report = _validate_sensor(
        df_max,
        df_max_processed,
        max_mpu_config,
        channels=MAX_CHANNELS,
        name=MAX_NAME
    )

    mpu_report = _validate_sensor(
        df_mpu,
        df_mpu_processed,
        max_mpu_config,
        channels=MPU_CHANNELS,
        name=MPU_NAME
    )

    breathing_report = _validate_breathing_data(df_breathing_data, breathing_config)

    checks = [max_report["status"], mpu_report["status"], breathing_report["status"]]
    overall = "FAIL" if "FAIL" in checks else "PASS"

    return {
        "session": str(session_number),
        "status": overall,
        "max30102": max_report,
        "mpu6050": mpu_report,
        "breathing_data": breathing_report,
    }


def _validate_sensor(
        df: pd.DataFrame,
        df_processed: pd.DataFrame,
        config: MaxMpuValidationConfig,
        channels: list[str],
        name: str,
):
    # params
    time_column = config.time_column
    dt_us_column = config.dt_us_column(name)
    target_fs = config.target_fs
    tolerance_percent = config.tolerance_percent
    max_jitter_ms = config.max_jitter_ms
    gap_threshold_ms = config.gap_threshold_ms
    max_allowed_gaps = config.max_allowed_gaps
    flatline_min_samples = config.flatline_min_samples
    mean_quality_threshold = config.mean_quality_threshold
    min_val, max_val = config.min_signal_value(name), config.max_signal_value(name)

    # todo Sofia: create estimate_quality_config
    if name == MAX_NAME:
        methods: list[str] = MaxPreprocessingConfig().estimate_quality.methods
    else:
        methods: list[str] = MpuPreprocessingConfig().estimate_quality.methods

    # validation checks
    sr = _check_sampling_rate(df, time_column, target_fs, tolerance_percent)
    ta = _check_time_axis(df, dt_us_column, time_column, max_jitter_ms)
    gaps = _check_gaps(df, dt_us_column, time_column, gap_threshold_ms, max_allowed_gaps)
    sensor = _check_sensor_status(df, channels, time_column, flatline_min_samples, min_val, max_val)
    quality = _validate_quality(df_processed, channels, methods, mean_quality_threshold)

    checks = [sr["status"], ta["status"], gaps["status"], sensor["status"], quality["status"]]
    overall = "FAIL" if "FAIL" in checks else "PASS"

    # combine bad segments from all checks
    bad_segments = gaps.pop("bad_segments", []) + sensor.pop("bad_segments", [])
    bad_segments.sort(key=_get_start_time)

    return {
        "status": overall,
        "sampling_rate": sr,
        "time_axis": ta,
        "gaps": gaps,
        "sensor_status": sensor,
        "sensor_quality": quality,
        "bad_segments": bad_segments,
    }


def _validate_breathing_data(
    df: pd.DataFrame,
    config: BreathingValidationConfig,
):
    # params
    time_column = config.time_column
    max_jitter_ms = config.max_jitter_ms
    flatline_min_samples = config.flatline_min_samples
    channels = config.channels_to_check
    min_val, max_val = config.min_value, config.max_value

    # validation checks
    ta = _check_time_axis_breathing(df, time_column, max_jitter_ms)
    sensor = _check_sensor_status(df, channels, time_column, flatline_min_samples, min_val, max_val)

    checks = [ta["status"], sensor["status"]]
    overall = "FAIL" if "FAIL" in checks else "PASS"

    return {
        "status": overall,
        "time_axis": ta,
        "sensor_status": sensor,
    }


def _check_sampling_rate(
        df: pd.DataFrame,
        time_col: str,
        target_fs: float,
        tol_pct: float,
):
    n = len(df)
    if n < 2:
        return {"status": "FAIL", "reason": "less_than_2_samples", "fs_hz": None}

    duration = df[time_col].iloc[-1] - df[time_col].iloc[0]
    if duration <= 0:
        return {"status": "FAIL", "reason": "non_positive_duration", "fs_hz": None}

    fs_hz = (n - 1) / duration
    low_bound = target_fs - (tol_pct * target_fs / 100)
    high_bound = target_fs + (tol_pct * target_fs / 100)

    status = "PASS" if low_bound <= fs_hz <= high_bound else "FAIL"

    return {
        "status": status,
        "fs_hz": round(float(fs_hz), 4),
        "duration_s": round(float(duration), 3),
        "n_samples": n,
    }


def _check_time_axis(
        df: pd.DataFrame,
        dt_col: str,
        time_col: str,
        max_jitter_ms: float,
):
    if len(df) < 2:
        return {"status": "FAIL", "reason": "less_than_2_samples"}

    mask = df[time_col].diff().dropna() <= 0
    non_monotonic_count = int(mask.sum())

    dt_ms = df[dt_col] / 1000.0
    jitter_ms = float(dt_ms.std())
    #TODO: add with time the same validation
    status = "PASS" if (jitter_ms < max_jitter_ms and non_monotonic_count == 0) else "FAIL"

    return {
        "status": status,
        "non_monotonic_count": non_monotonic_count,
        "jitter_ms": round(jitter_ms, 4),
    }


def _check_gaps(
        df: pd.DataFrame,
        dt_col: str,
        time_col: str,
        gap_threshold_ms: float,
        max_allowed_gaps: int,
):
    if len(df) < 2:
        return {"status": "FAIL", "reason": "less_than_2_samples", "bad_segments": []}

    dt_ms = df[dt_col] / 1000.0
    mask = dt_ms > gap_threshold_ms
    gap_count = int(mask.sum())
    max_gap_ms = float(dt_ms.max())

    bad_segments = []
    for idx in df.index[mask]:
        if idx == 0:
            continue
        bad_segments.append({
            "t_start": float(df[time_col].iloc[idx - 1]),
            "t_end": float(df[time_col].iloc[idx]),
            "duration_ms": round(float(dt_ms.iloc[idx]), 3),
            "reason": "gap",
        })

    status = "PASS" if gap_count <= max_allowed_gaps else "FAIL"

    return {
        "status": status,
        "gap_count": gap_count,
        "max_gap_ms": round(max_gap_ms, 3),
        "bad_segments": bad_segments,
    }


# check sensor status (NaN, flatline, clipping)
def _check_sensor_status(
        df: pd.DataFrame,
        channels: list[str],
        time_col: str,
        flatline_min_samples: int,
        min_val: int | None,
        max_val: int | None,
):
    if len(df) < 2:
        return {"status": "FAIL", "reason": "less_than_2_samples", "bad_segments": []}

    channel_reports = {}
    bad_segments = []
    has_issues = False

    for ch in channels:
        if ch not in df.columns:
            channel_reports[ch] = {"status": "FAIL", "reason": "missing_column"}
            has_issues = True
            continue

        s = df[ch]

        # NaN check
        nan_mask = s.isna()
        nan_count = int(nan_mask.sum())
        bad_segments.extend(_extract_segments(df, nan_mask, time_col, "nan", ch))

        # flatline check
        flat_mask = s.diff() == 0
        flat_segs = _extract_segments(df, flat_mask, time_col, "flatline", ch, min_samples=flatline_min_samples)
        bad_segments.extend(flat_segs)

        # clipping check
        clip_count = 0
        if min_val is not None or max_val is not None:
            clip_mask = pd.Series(False, index=df.index)
            if min_val is not None:
                clip_mask = clip_mask | (s <= min_val)
            if max_val is not None:
                clip_mask = clip_mask | (s >= max_val)
            clip_count = int(clip_mask.sum())
            bad_segments.extend(_extract_segments(df, clip_mask, time_col, "clipping", ch))

        ch_fail = (nan_count > 0) or (len(flat_segs) > 0) or (clip_count > 0)
        if ch_fail:
            has_issues = True

        channel_reports[ch] = {
            "status": "FAIL" if ch_fail else "PASS",
            "nan_count": nan_count,
            "flatline_segments": len(flat_segs),
            "clip_count": clip_count,
        }

    return {
        "status": "FAIL" if has_issues else "PASS",
        "channels": channel_reports,
        "bad_segments": bad_segments,
    }


# extract continuous bad segments from a boolean mask
def _extract_segments(df, mask, time_col, reason, channel, min_samples=1):
    segments = []
    times = df[time_col].to_numpy()
    flags = mask.to_numpy()

    start = None
    for i, is_bad in enumerate(flags):
        if is_bad and start is None:
            start = i
        elif not is_bad and start is not None:
            length = i - start
            if length >= min_samples:
                segments.append({
                    "t_start": float(times[start]),
                    "t_end": float(times[i - 1]),
                    "n_samples": length,
                    "channel": channel,
                    "reason": reason,
                })
            start = None

    # handle bad segment at the end of file
    if start is not None:
        length = len(flags) - start
        if length >= min_samples:
            segments.append({
                "t_start": float(times[start]),
                "t_end": float(times[-1]),
                "n_samples": length,
                "channel": channel,
                "reason": reason,
            })

    return segments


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


def _check_time_axis_breathing(
        df: pd.DataFrame,
        time_col: str,
        max_jitter_ms: float,
):
    if len(df) < 2:
        return {"status": "FAIL", "reason": "less_than_2_samples"}

    mask = df[time_col].diff().dropna() <= 0
    non_monotonic_count = int(mask.sum())

    jitter_ms = float(df[time_col].std())

    status = "PASS" if (jitter_ms < max_jitter_ms and non_monotonic_count == 0) else "FAIL"

    return {
        "status": status,
        "non_monotonic_count": non_monotonic_count,
        "jitter_ms": round(jitter_ms, 4),
    }


def _get_start_time(segment):
    return segment["t_start"]
