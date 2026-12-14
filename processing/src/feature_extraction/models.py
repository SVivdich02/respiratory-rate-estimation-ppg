from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class RawWindow:
    window_idx: int
    start: float
    end: float
    mpu_timestamps: np.ndarray
    mpu_signal: np.ndarray
    max_timestamps: np.ndarray
    max_signal: np.ndarray


@dataclass
class MpuWindowResult:
    channel: str
    sampling_rate: float
    timestamps: np.ndarray
    signal: np.ndarray
    target_signal: np.ndarray
    quality: np.ndarray
    peaks: np.ndarray
    troughs: np.ndarray

    @property
    def mean_quality(self) -> float:
        if len(self.quality) == 0 or np.all(np.isnan(self.quality)):
            return 0.0
        return float(np.nanmean(self.quality))

    @property
    def std_quality(self) -> float:
        if len(self.quality) == 0 or np.all(np.isnan(self.quality)):
            return 0.0
        return float(np.nanstd(self.quality))

    @property
    def num_peaks(self) -> int:
        return len(self.peaks)


@dataclass
class MaxWindowResult:
    channel: str
    sampling_rate: float
    timestamps: np.ndarray
    signal: np.ndarray
    ppg_biomarkers: pd.DataFrame

    @property
    def mean_ppg_biomarkers(self) -> dict[str, float]:
        if self.ppg_biomarkers.empty:
            return {}
        return (
            self.ppg_biomarkers.drop(columns=["beat_start_idx"], errors="ignore")
            .mean(numeric_only=True)
            .to_dict()
        )


@dataclass
class WindowResult:
    window_idx: int
    start: float
    end: float
    mpu: MpuWindowResult
    max: MaxWindowResult