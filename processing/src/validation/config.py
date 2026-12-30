from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class CommonBeforePrConfig:
    time_column: str = "t_s"
    target_fs: float = 100.0
    tolerance_percent: float = 0.5
    max_jitter_ms: float = 1.0
    gap_threshold_ms: float = 15.0
    max_allowed_gaps: int = 0
    flatline_min_samples: int = 50


@dataclass(frozen=True)
class MaxBeforePrConfig:
    t_pc_ms_column = "max_t_pc_ms"
    dt_us_column = "max_dt_us"
    min_signal_value: int = 0
    max_signal_value: int = 262143


@dataclass(frozen=True)
class MpuBeforePrConfig:
    t_pc_ms_column = "mpu_t_pc_ms"
    dt_us_column = "mpu_dt_us"


@dataclass(frozen=True)
class BreathingBeforePrConfig:
    t_pc_ms_column = "t_pc_ms"


@dataclass(frozen=True)
class MaxAfterPrConfig:
    mean_quality_threshold: float = 0.7


@dataclass(frozen=True)
class MpuAfterPrConfig:
    mean_quality_threshold: float = 0.7


@lru_cache(maxsize=1)
def get_common_before_pr_config() -> CommonBeforePrConfig:
    return CommonBeforePrConfig()


@lru_cache(maxsize=1)
def get_max_before_pr_config() -> MaxBeforePrConfig:
    return MaxBeforePrConfig()


@lru_cache(maxsize=1)
def get_mpu_before_pr_config() -> MpuBeforePrConfig:
    return MpuBeforePrConfig()


@lru_cache(maxsize=1)
def get_breathing_before_pr_config() -> BreathingBeforePrConfig:
    return BreathingBeforePrConfig()


@lru_cache(maxsize=1)
def get_max_after_pr_config() -> MaxAfterPrConfig:
    return MaxAfterPrConfig()


@lru_cache(maxsize=1)
def get_mpu_after_pr_config() -> MpuAfterPrConfig:
    return MpuAfterPrConfig()
