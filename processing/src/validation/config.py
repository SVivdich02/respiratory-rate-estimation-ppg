from dataclasses import dataclass, field
from functools import lru_cache

from constants import MAX_NAME


@dataclass(frozen=True)
class MaxValidationConfig:
    min_signal_value: int = 0
    max_signal_value: int = 262143


@dataclass(frozen=True)
class ValidationConfig:
    time_column: str = "t_s"
    target_fs: float = 100.0
    tolerance_percent: float = 0.5
    max_jitter_ms: float = 1.0
    gap_threshold_ms: float = 15.0
    max_allowed_gaps: int = 0
    flatline_min_samples: int = 50
    mean_quality_threshold: float = 0.7
    max_config: MaxValidationConfig = field(default_factory=MaxValidationConfig)

    def min_signal_value(self, sensor: str) -> int | None:
        if sensor == MAX_NAME:
            return self.max_config.min_signal_value
        return None

    def max_signal_value(self, sensor: str) -> int | None:
        if sensor == MAX_NAME:
            return self.max_config.max_signal_value
        return None

    def dt_us_column(self, sensor: str) -> str:
        return sensor + "_dt_us"


@lru_cache(maxsize=1)
def get_validation_config() -> ValidationConfig:
    return ValidationConfig()
