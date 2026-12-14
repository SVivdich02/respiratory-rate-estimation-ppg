from dataclasses import dataclass, field


@dataclass(frozen=True)
class WindowExtractionConfig:
    channel: str
    window_length: int = 30
    window_overlap: float = 0.1
    use_nk_clean: bool = False
    min_samples: int = 10
    bad_quality_threshold: float = 0.9


@dataclass(frozen=True)
class BandpassFilterConfig:
    lowcut: float
    highcut: float
    order: int  = 4


@dataclass(frozen=True)
class TrimEdgesFilterConfig:
    trim_sec: float = 2.0


@dataclass(frozen=True)
class EstimateQualityConfig:
    methods: list[str]


@dataclass(frozen=True)
class MaxPreprocessingConfig:
    time_column: str = "t_s"
    target_fs: float = 100.0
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
    time_column: str = "t_s"
    target_fs: float = 100.0
    plot_steps: bool = True
    bandpass_filter: BandpassFilterConfig = field(
        default_factory=lambda : BandpassFilterConfig(lowcut=0.1, highcut=0.5)
    )
    trim_edges_filter: TrimEdgesFilterConfig = field(default_factory=TrimEdgesFilterConfig)
    estimate_quality: EstimateQualityConfig = field(
            default_factory=lambda: EstimateQualityConfig(methods=["templatematch"])
    )
    window_extraction: WindowExtractionConfig = field(
        default_factory=lambda : WindowExtractionConfig(channel="a_z")
    )
