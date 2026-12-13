from functools import lru_cache

import neurokit2 as nk
import pandas as pd
from plotly.graph_objs import Figure

from constants import MPU_CHANNELS
from preprocessing.config import MpuPreprocessingConfig, WindowExtractionConfig, EstimateQualityConfig, \
    TrimEdgesFilterConfig, BandpassFilterConfig
from preprocessing.common import resample_to_uniform, bandpass_filter, trim_edges, normalize
from preprocessing.extract_windows import extract_windows, plot_all_windows, WindowResult


@lru_cache(maxsize=1)
def _get_config() -> MpuPreprocessingConfig:
    return MpuPreprocessingConfig()


def _estimate_quality(
        df: pd.DataFrame,
        channels: list[str],
        fs: float,
        estimate_quality_config: EstimateQualityConfig,
):
    # params
    method: str = estimate_quality_config.method

    for channel in channels:
        channel_clean = df[channel].to_numpy()

        df[f"{channel}_quality"] = nk.rsp_quality(
            channel_clean,
            sampling_rate=fs,
            method=method,
        )
    return df


def preprocess_mpu_session(
        df_mpu: pd.DataFrame,
        session_number: str,
        t_start: str,
        t_end: str
) -> tuple[pd.DataFrame, list[WindowResult], Figure]:
    # params
    time_column = _get_config().time_column
    target_fs = _get_config().target_fs
    plot_steps = _get_config().plot_steps
    bandpass_config: BandpassFilterConfig = _get_config().bandpass_filter
    trim_edges_config: TrimEdgesFilterConfig = _get_config().trim_edges_filter
    estimate_quality_config: EstimateQualityConfig = _get_config().estimate_quality
    window_extraction_config: WindowExtractionConfig = _get_config().window_extraction

    # todo Sofia: df_mpu["a"] = np.sqrt(df_mpu["a_x"]**2+df_mpu["a_y"]**2+df_mpu["a_z"]**2)
    steps = {}
    if plot_steps:
        steps["0_raw"] = df_mpu.copy()

    df_mpu = resample_to_uniform(df_mpu, MPU_CHANNELS, target_fs, time_column, t_start=t_start, t_end=t_end)
    if plot_steps:
        steps["1_resampled"] = df_mpu.copy()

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

    windows = extract_windows(
        df=df_mpu,
        time_column=time_column,
        sampling_rate=target_fs,
        window_extraction_config=window_extraction_config,
    )

    fig = plot_all_windows(
        df=df_mpu,
        session_number=session_number,
        time_column=time_column,
        windows=windows,
        window_extraction_config=window_extraction_config,
    )

    return df_mpu, windows, fig, steps, target_fs
