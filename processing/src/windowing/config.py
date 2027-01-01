from dataclasses import dataclass, field
from functools import lru_cache


@dataclass(frozen=True)
class EstimateQualityConfig:
    channels: list[str]
    methods: list[str]
    # todo Sofia: and std_quality_threshold??
    mean_quality_threshold: float


@dataclass(frozen=True)
class MaxWindowingConfig:
    channels_for_saving: list[str] = field(default_factory=lambda: ["red", "ir", "max_t_pc_ms"])
    estimate_quality_config: EstimateQualityConfig = field(
        default_factory=lambda: EstimateQualityConfig(
            channels=["red", "ir"],
            methods=["templatematch", "ho2025"],
            mean_quality_threshold=0.7
        )
    )


@dataclass(frozen=True)
class MpuWindowingConfig:
    channels_for_saving: list[str] = field(default_factory=lambda: ["a_z", "mpu_t_pc_ms"])
    estimate_quality_config: EstimateQualityConfig = field(
        default_factory=lambda: EstimateQualityConfig(
            channels=["a_z"],
            methods=["templatematch"],
            mean_quality_threshold=0.7
        )
    )


@dataclass(frozen=True)
class BreathingWindowingConfig:
    channels_for_saving: list[str] = field(default_factory=lambda: [
        "t_pc_ms", "sine_val", "derivative", "freq_hz", "block_type", "sub_label", "peak"
    ])


@dataclass(frozen=True)
class WindowingConfig:
    fs: float = 100.0
    window_length_s: int = 15
    window_overlap_percent: float = 0.1
    time_column: str = "t_s"
    mpu_breathing_max_diff: int = 2
    max_config: MaxWindowingConfig = field(default_factory=MaxWindowingConfig)
    mpu_config: MpuWindowingConfig = field(default_factory=MpuWindowingConfig)
    breathing_config: BreathingWindowingConfig = field(default_factory=BreathingWindowingConfig)


@lru_cache(maxsize=1)
def get_windowing_config() -> WindowingConfig:
    return WindowingConfig()
