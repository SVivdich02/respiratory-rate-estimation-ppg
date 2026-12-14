from functools import lru_cache

import neurokit2 as nk
import pandas as pd

from constants import MAX_CHANNELS
from preprocessing.config import MaxPreprocessingConfig, BandpassFilterConfig, TrimEdgesFilterConfig, \
    EstimateQualityConfig
from preprocessing.common import resample_to_uniform, bandpass_filter, trim_edges, normalize



@lru_cache(maxsize=1)
def _get_config() -> MaxPreprocessingConfig:
    return MaxPreprocessingConfig()


def invert_signal(
        df: pd.DataFrame,
        channels: list[str],
):
    df_inv = df.copy()

    for channel in channels:
        df_inv[channel] = -df_inv[channel]

    return df_inv


def estimate_quality(
        df,
        channels: list[str],
        fs: float,
        estimate_quality_config: EstimateQualityConfig,
):
    # params
    methods: str = estimate_quality_config.methods

    for channel in channels:
        for method in methods:
            channel_clean = df[channel].to_numpy()

            df[f"{channel}_quality_{method}"] = nk.ppg_quality(
                channel_clean,
                sampling_rate=int(fs),
                method=method
            )

    return df


def preprocess_max_session(
        df_max: pd.DataFrame,
        t_start: float,
        t_end: float
):
    # params
    time_column = _get_config().time_column
    target_fs = _get_config().target_fs
    plot_steps = _get_config().plot_steps
    bandpass_config: BandpassFilterConfig = _get_config().bandpass_filter
    trim_edges_config: TrimEdgesFilterConfig = _get_config().trim_edges_filter
    estimate_quality_config: EstimateQualityConfig = _get_config().estimate_quality

    steps = {}
    if plot_steps:
        steps["0_raw"] = df_max.copy()
    
    df_max = resample_to_uniform(df_max, MAX_CHANNELS, target_fs, time_column, t_start=t_start, t_end=t_end)
    if plot_steps:
        steps["1_resampled"] = df_max.copy()

    df_max = invert_signal(df_max, MAX_CHANNELS)
    if plot_steps:
        steps["2_inverted"] = df_max.copy()

    df_max = bandpass_filter(df_max, MAX_CHANNELS, target_fs, bandpass_config)
    if plot_steps:
        steps["3_bandpass"] = df_max.copy()

    df_max = trim_edges(df_max, target_fs, trim_edges_config)
    if plot_steps:
        steps["4_trimmed"] = df_max.copy()

    df_max = normalize(df_max, MAX_CHANNELS)
    if plot_steps:
        steps["5_normalized"] = df_max.copy()

    df_max = estimate_quality(df_max, MAX_CHANNELS, target_fs, estimate_quality_config)

    return df_max, steps, target_fs
