from dataclasses import dataclass, field


@dataclass(frozen=True)
class WindowingConfig:
    window_length: int = 30
    window_overlap: float = 0.1


@dataclass(frozen=True)
class SensorConfig:
    channel: str
    use_nk_clean: bool = False
    min_samples: int = 10
    bad_quality_threshold: float = 0.9


@dataclass(frozen=True)
class EstimateQualityConfig:
    method: str = "templatematch"


@dataclass(frozen=True)
class FeatureConfig:
    time_column: str = "t_s"
    target_fs: float = 100.0

    windowing: WindowingConfig = field(default_factory=WindowingConfig)
    estimate_quality: EstimateQualityConfig = field(default_factory=EstimateQualityConfig)
    mpu: SensorConfig = field(default_factory=lambda: SensorConfig(channel="a_z"))
    max: SensorConfig = field(default_factory=lambda: SensorConfig(channel="ir"))