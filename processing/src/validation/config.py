from dataclasses import dataclass, field

from src.constants import MAX_NAME


@dataclass(frozen=True)
class ValidationMaxConfig:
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
    max_config: ValidationMaxConfig = field(default_factory=ValidationMaxConfig)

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
