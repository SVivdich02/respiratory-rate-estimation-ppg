from dataclasses import dataclass, field
from functools import lru_cache


@dataclass(frozen=True)
class BandpassFilterExperimentConfig:
    lowcut: list[float]
    lowcut_default: float
    highcut: list[float]
    highcut_default: float
    order: list[int] 
    order_default: int


@dataclass(frozen=True)
class MaxExperimentConfig:
    time_column: str = "t_s"
    target_fs: float = 100.0
    bandpass_filter: BandpassFilterExperimentConfig = field(
        default_factory=lambda: BandpassFilterExperimentConfig(
            lowcut=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
            lowcut_default=0.1,
            highcut=[2.5, 5.0, 7.5, 10.0, 12.0, 25.0],
            highcut_default=12.0,
            order=[1, 2, 3, 4, 5, 6, 7, 8],
            order_default=4
        )
    )


@dataclass(frozen=True)
class MpuExperimentConfig:
    time_column: str = "t_s"
    target_fs: float = 100.0
    bandpass_filter: BandpassFilterExperimentConfig = field(
       default_factory=lambda: BandpassFilterExperimentConfig(
            lowcut=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
            lowcut_default=0.1,
            highcut=[2.5, 5.0, 7.5, 10.0, 12.0, 25.0],
            highcut_default=12.0,
            order=[1, 2, 3, 4, 5, 6, 7, 8],
            order_default=4
        )
    )


@lru_cache(maxsize=1)
def get_max_experiment_config() -> MaxExperimentConfig:
    return MaxExperimentConfig()


@lru_cache(maxsize=1)
def get_mpu_experiment_config() -> MpuExperimentConfig:
    return MpuExperimentConfig()
