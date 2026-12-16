import neurokit2 as nk
import pandas as pd

from constants import MPU_CHANNELS, MPU_CHANNELS_INTERP
from preprocessing.config import EstimateQualityConfig, TrimEdgesFilterConfig, BandpassFilterConfig, get_mpu_preprocessing_config
from preprocessing.common import resample_to_uniform, bandpass_filter, trim_edges, normalize


def _estimate_quality(
        df: pd.DataFrame,
        channels: list[str],
        fs: float,
        estimate_quality_config: EstimateQualityConfig,
):
    # params
    methods: list[str] = estimate_quality_config.methods

    for channel in channels:
        for method in methods:
            channel_clean = df[channel].to_numpy()

            df[f"{channel}_quality_{method}"] = nk.rsp_quality(
                channel_clean,
                sampling_rate=int(fs),
                method=method,
            )

    return df


def preprocess_mpu_session(
        df_mpu: pd.DataFrame,
        time_column: str,
        target_fs: float,
        t_start: float,
        t_end: float
):
    # params
    config = get_mpu_preprocessing_config()
    plot_steps = config.plot_steps
    bandpass_config: BandpassFilterConfig = config.bandpass_filter
    trim_edges_config: TrimEdgesFilterConfig = config.trim_edges_filter
    estimate_quality_config: EstimateQualityConfig = config.estimate_quality

    steps = {}
    if plot_steps:
        steps["0_raw"] = df_mpu.copy()

    df_mpu = resample_to_uniform(df_mpu, MPU_CHANNELS_INTERP, target_fs, time_column, t_start=t_start, t_end=t_end)
    df_mpu_interp = df_mpu.copy()
    if plot_steps:
        steps["1_resampled"] = df_mpu_interp

    df_mpu = bandpass_filter(df_mpu, MPU_CHANNELS, target_fs, bandpass_config)
    if plot_steps:
        steps["2_bandpass"] = df_mpu.copy()

    df_mpu = trim_edges(df_mpu, target_fs, trim_edges_config)
    if plot_steps:
        steps["3_trimmed"] = df_mpu.copy()

    df_mpu = normalize(df_mpu, MPU_CHANNELS)
    if plot_steps:
        steps["4_normalized"] = df_mpu.copy()

    df_mpu = _estimate_quality(df_mpu, MPU_CHANNELS, target_fs, estimate_quality_config)

    return df_mpu, df_mpu_interp, steps
