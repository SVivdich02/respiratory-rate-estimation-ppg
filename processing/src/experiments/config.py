from dataclasses import dataclass, field


@dataclass(frozen=True)
class BandpassFilterConfig:
    lowcut: list[float]
    lowcut_default: float
    highcut: list[float]
    highcut_default: float
    order: list[int] 
    order_default: int

@dataclass(frozen=True)
class MaxPreprocessingConfig:
    time_column: str = "t_s"
    target_fs: float = 100.0
    bandpass_filter: BandpassFilterConfig = field(
        default_factory=lambda: BandpassFilterConfig(
            lowcut=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
            lowcut_default=0.1,
            highcut=[2.5, 5.0, 7.5, 10.0, 12.0, 25.0],
            highcut_default=12.0,
            order=[1, 2, 3, 4, 5, 6, 7, 8],
            order_default=4
        )
    )

@dataclass(frozen=True)
class MpuPreprocessingConfig:
    time_column: str = "t_s"
    target_fs: float = 100.0
    bandpass_filter: BandpassFilterConfig = field(
       default_factory=lambda: BandpassFilterConfig(
            lowcut=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
            lowcut_default=0.1,
            highcut=[2.5, 5.0, 7.5, 10.0, 12.0, 25.0],
            highcut_default=12.0,
            order=[1, 2, 3, 4, 5, 6, 7, 8],
            order_default=4
        )
    )
