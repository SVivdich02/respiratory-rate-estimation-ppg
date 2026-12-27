from dataclasses import dataclass, field
from functools import lru_cache


@dataclass(frozen=True)
class BandpassFilterConfig:
    lowcut: float
    highcut: float
    order: int = 4


@dataclass(frozen=True)
class TrimEdgesFilterConfig:
    trim_sec: float = 2.0


@dataclass(frozen=True)
class EstimateQualityConfig:
    methods: list[str]


@dataclass(frozen=True)
class PreprocessingCommonConfig:
    time_column: str = "t_s"
    target_fs: float = 100.0


@dataclass(frozen=True)
class MaxPreprocessingConfig:
    plot_steps: bool = True
    bandpass_filter: BandpassFilterConfig = field(
        default_factory=lambda: BandpassFilterConfig(lowcut=0.1, highcut=12.0)
    )
    trim_edges_filter: TrimEdgesFilterConfig = field(default_factory=TrimEdgesFilterConfig)
    estimate_quality: EstimateQualityConfig = field(
        default_factory=lambda: EstimateQualityConfig(methods=["templatematch", "ho2025"])
    )


@dataclass(frozen=True)
class MpuPreprocessingConfig:
    plot_steps: bool = True
    bandpass_filter: BandpassFilterConfig = field(
        default_factory=lambda : BandpassFilterConfig(lowcut=0.1, highcut=0.5)
    )
    trim_edges_filter: TrimEdgesFilterConfig = field(default_factory=TrimEdgesFilterConfig)
    estimate_quality: EstimateQualityConfig = field(
            default_factory=lambda: EstimateQualityConfig(methods=["templatematch"])
    )


@dataclass(frozen=True)
class BreathingDataPreprocessingConfig:
    trim_edges_filter: TrimEdgesFilterConfig = field(default_factory=TrimEdgesFilterConfig)


@lru_cache(maxsize=1)
def get_max_preprocessing_config() -> MaxPreprocessingConfig:
    return MaxPreprocessingConfig()


@lru_cache(maxsize=1)
def get_mpu_preprocessing_config() -> MpuPreprocessingConfig:
    return MpuPreprocessingConfig()


@lru_cache(maxsize=1)
def get_breathing_data_preprocessing_config() -> BreathingDataPreprocessingConfig:
    return BreathingDataPreprocessingConfig()


@lru_cache(maxsize=1)
def get_common_preprocessing_config() -> PreprocessingCommonConfig:
    return PreprocessingCommonConfig()
