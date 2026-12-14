import logging
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from constants import MAX_CHANNELS
from feature_extraction.config import MaxFeatureConfig
from preprocessing.max.preprocessing_max import estimate_quality

BIOMARKER_COLUMNS = [
    "beat_start_idx", "Tsp", "Tpi", "Tsp/Asp", "Tu", "Tv", "Tb", "Av/Au", "Ab/Aa"
]


def find_ppg_onsets(ppg_clean: np.ndarray, fs: float) -> np.ndarray:
    info = nk.ppg_findpeaks(ppg_clean, sampling_rate=int(round(fs)))
    peaks = np.asarray(info.get("PPG_Peaks", []), dtype=int)

    if len(peaks) < 2:
        return np.asarray([], dtype=int)

    onsets = []
    for i in range(len(peaks) - 1):
        p1, p2 = int(peaks[i]), int(peaks[i + 1])
        if p2 > p1:
            onset = p1 + int(np.argmin(ppg_clean[p1:p2]))
            onsets.append(onset)

    return np.asarray(onsets, dtype=int)


def extract_selected_biomarkers(
    ppg_clean: np.ndarray,
    onsets: np.ndarray,
    fs: float,
) -> pd.DataFrame:
    win = int(round(0.08 * fs)) | 1
    win = max(win, 5)

    if len(ppg_clean) < win or len(onsets) < 2:
        return pd.DataFrame(columns=BIOMARKER_COLUMNS)

    vpg = savgol_filter(ppg_clean, window_length=win, polyorder=3, deriv=1, delta=1.0 / fs)
    apg = savgol_filter(ppg_clean, window_length=win, polyorder=3, deriv=2, delta=1.0 / fs)

    rows = []
    for i in range(len(onsets) - 1):
        start, end = int(onsets[i]), int(onsets[i + 1])
        beat_len = end - start

        tpi = beat_len / fs
        if not (0.3 <= tpi <= 2.0):
            continue

        seg_ppg = ppg_clean[start:end]
        seg_vpg = vpg[start:end]
        seg_apg = apg[start:end]

        sp = int(np.argmax(seg_ppg))
        if sp == 0 or sp >= beat_len - 1:
            continue

        asp = seg_ppg[sp] - seg_ppg[0]
        if asp <= 0:
            continue

        u = int(np.argmax(seg_vpg[: sp + 1]))
        v = sp + int(np.argmin(seg_vpg[sp:]))

        au = seg_vpg[u]
        av = seg_vpg[v]

        a = int(np.argmax(seg_apg[: max(u + 1, 1)]))
        b_search_end = min(beat_len, max(v + 1, sp + int(0.15 * fs)))
        b = a + int(np.argmin(seg_apg[a:b_search_end]))

        aa = seg_apg[a]
        ab = seg_apg[b]

        rows.append(
            {
                "beat_start_idx": start,
                "Tsp": sp / fs,
                "Tpi": tpi,
                "Tsp/Asp": (sp / fs) / asp,
                "Tu": u / fs,
                "Tv": v / fs,
                "Tb": b / fs,
                "Av/Au": av / au if au != 0 else np.nan,
                "Ab/Aa": ab / aa if aa != 0 else np.nan,
            }
        )

    return pd.DataFrame(rows, columns=BIOMARKER_COLUMNS)


def extract_ppg_biomarkers_for_window(
    ppg_signal: np.ndarray,
    fs: float,
    min_samples: int = 10,
    maxFeatureConfig: MaxFeatureConfig | None = None,
) -> pd.DataFrame:
    if len(ppg_signal) < min_samples or np.all(np.isnan(ppg_signal)):
        return pd.DataFrame(columns=BIOMARKER_COLUMNS)

    target_signal = ppg_signal.copy()

    try:
        df_max = estimate_quality(df_max, MAX_CHANNELS, fs, maxFeatureConfig.estimate_quality)
        for method, threshold in zip(maxFeatureConfig.estimate_quality.methods, maxFeatureConfig.estimate_quality.threshold):
            channel = maxFeatureConfig.max.channel

            mean_value = df_max[f"{channel}_quality_{method}"].mean()
        
            if mean_value < threshold:
                print(f"PPG quality ({method}) below threshold: {mean_value:.3f} < {threshold}")
                return pd.DataFrame(columns=BIOMARKER_COLUMNS)

    except Exception as exc:
        print("nk.rsp_quality failed: %s", exc)
        quality = np.zeros(len(target_signal), dtype=float)

    try:
        ppg_clean = (ppg_signal.copy())
        onsets = find_ppg_onsets(ppg_clean, fs=fs)
        return extract_selected_biomarkers(ppg_clean, onsets=onsets, fs=fs)
    except Exception as exc:
        print("PPG biomarker extraction failed: %s", exc)
        return pd.DataFrame(columns=BIOMARKER_COLUMNS)