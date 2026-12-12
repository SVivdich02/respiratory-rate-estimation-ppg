import argparse
import json
import pandas as pd
from utils.session_io import get_session_dir, list_sessions, load_session, load_session_parquet

#config
MAX_CHANNELS = ["red", "ir"]
MPU_CHANNELS = ["a_x", "a_y", "a_z", "g_x", "g_y", "g_z"]

#check sampling rate
def check_sampling_rate(df, time_col="t_s", target_fs=100.0, tol_pct=0.5):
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


#check problems with time
def check_time_axis(df, time_col="t_s", dt_col="max_dt_us", max_jitter_ms=1.0):
    if len(df) < 2:
        return {"status": "FAIL", "reason": "less_than_2_samples"}

    dt_ms = df[dt_col] / 1000.0
    mask = df[time_col].diff().dropna() <= 0
    non_monotonic_count = int(mask.sum())

    jitter_ms = float(dt_ms.std())
    #TODO: add with time the same validation
    status = "PASS" if (jitter_ms < max_jitter_ms and non_monotonic_count == 0) else "FAIL"

    return {
        "status": status,
        "non_monotonic_count": non_monotonic_count,
        "jitter_ms": round(jitter_ms, 4),
    }


#check gaps
def check_gaps(df, time_col="t_s", dt_col="max_dt_us", gap_threshold_ms=15.0, max_allowed_gaps=0):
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


#extract continuous bad segments from a boolean mask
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

    #handle bad segment at the end of file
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


#check sensor status (NaN, flatline, clipping)
def check_sensor_status(df, channels, time_col="t_s", flatline_min_samples=50, min_val=None, max_val=None):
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

        #NaN check
        nan_mask = s.isna()
        nan_count = int(nan_mask.sum())
        bad_segments.extend(_extract_segments(df, nan_mask, time_col, "nan", ch))

        #flatline check
        flat_mask = s.diff() == 0
        flat_segs = _extract_segments(df, flat_mask, time_col, "flatline", ch, min_samples=flatline_min_samples)
        bad_segments.extend(flat_segs)

        #clipping check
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


def _get_start_time(segment):
    return segment["t_start"]

def validate_ppg_quality(session_number):
    df_max = load_session_parquet(session_number, "max")
    channel_reports = {}
    has_issues = False

    for channel in ["ir", "red"]:
        mean_value = df_max[f"{channel}_quality"].mean()
        std_value  = df_max[f"{channel}_quality"].std()

        status = "FAIL" if mean_value < 0.5 else "PASS"
        if status == "FAIL":
            has_issues = True

        channel_reports[channel] = {
                    "status": status,
                    "mean_value": mean_value,
                    "std_value": std_value,
                }

    return {
            "status": "FAIL" if has_issues else "PASS",
            "channels": channel_reports,
        }


def validate_mpu_quality(session_number):
    df_mpu = load_session_parquet(session_number, "mpu")
    channel_reports = {}
    has_issues = False

    for channel in ["a_x", "a_y", "a_z", "g_x", "g_y", "g_z"]:
        mean_value = df_mpu[f"{channel}_quality"].mean()
        std_value  = df_mpu[f"{channel}_quality"].std()

        status = "FAIL" if mean_value < 0.5 else "PASS"
        if status == "FAIL":
            has_issues = True

        channel_reports[channel] = {
                    "status": status,
                    "mean_value": mean_value,
                    "std_value": std_value,
                }

    return {
            "status": "FAIL" if has_issues else "PASS",
            "channels": channel_reports,
        }


#run all checks for one sensor
def _validate_sensor(df, channels, min_val=None, max_val=None, name="max", session_number="1"):
    sr = check_sampling_rate(df)
    ta = check_time_axis(df, dt_col=name+"_dt_us")
    gaps = check_gaps(df, dt_col=name+"_dt_us")
    sensor = check_sensor_status(df, channels=channels, min_val=min_val, max_val=max_val)
    quality = None
    if name == "max":
        quality = validate_ppg_quality(session_number)
    elif name == "mpu":
        quality = validate_mpu_quality(session_number)

    #TODO: rewrite this part
    checks = [sr["status"], ta["status"], gaps["status"], sensor["status"], quality["status"]]
    overall = "FAIL" if "FAIL" in checks else "PASS"

    #combine bad segments from all checks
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


def validate_session(session_number):
    #load MPU and MAX data for the session
    df_max, df_mpu = load_session(session_number)

    max_report = _validate_sensor(df_max, channels=MAX_CHANNELS, min_val=0, max_val=262143, name="max", session_number=session_number)
    mpu_report = _validate_sensor(df_mpu, channels=MPU_CHANNELS, name="mpu", session_number=session_number)

    overall = "PASS" if (max_report["status"] == "PASS" and mpu_report["status"] == "PASS") else "FAIL"

    report = {
        "session": str(session_number),
        "status": overall,
        "max30102": max_report,
        "mpu6050": mpu_report,
    }

    #save validation report to the session folder
    output_path = get_session_dir(session_number) / f"validation_{session_number}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {output_path}")

    return report


def validate_all_sessions():
    #loop through all session folders in chronological order
    for session_number in list_sessions():
        validate_session(session_number)


if __name__ == "__main__":
    #parse optional session ID from the command line
    parser = argparse.ArgumentParser()
    parser.add_argument("session", nargs="?", default=None, help="Session number (omit to run all)")
    args = parser.parse_args()

    #run a single session if provided, otherwise run all
    if args.session is not None:
        validate_session(args.session)
    else:
        validate_all_sessions()
