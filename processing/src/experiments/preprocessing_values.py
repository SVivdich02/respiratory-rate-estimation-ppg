from functools import lru_cache

import pandas as pd

from constants import MAX_CHANNELS, MPU_CHANNELS
from preprocessing.common import get_common_time_range, resample_to_uniform
from experiments.config import BandpassFilterConfig
from preprocessing.max.preprocessing_max import _get_config, invert_signal
from utils.session_io import list_sessions, load_session
from visualization.experiments_visualization import visualize_filter_cutoffs, visualize_filter_orders
from experiments.config import MaxPreprocessingConfig, BandpassFilterConfig, MpuPreprocessingConfig

@lru_cache(maxsize=1)
def _get_config() -> MaxPreprocessingConfig:
    return MaxPreprocessingConfig()

@lru_cache(maxsize=1)
def _get_config() -> MpuPreprocessingConfig:
    return MpuPreprocessingConfig()

def experiment_max_preprocess_values_session(
        df_max: pd.DataFrame,
        session_number: str,
        t_start: str,
        t_end: str
):
    # params
    time_column = _get_config().time_column
    target_fs = _get_config().target_fs
    bandpass_config: BandpassFilterConfig = _get_config().bandpass_filter

    df_max = resample_to_uniform(df_max, MAX_CHANNELS, target_fs, time_column, t_start=t_start, t_end=t_end)
    df_max = invert_signal(df_max, MAX_CHANNELS)

    df_original = df_max.copy()

    for ch in MAX_CHANNELS:
        visualize_filter_orders(
            df=df_original,
            df_base=df_max,
            session_number=session_number,
            orders=bandpass_config.order,
            lowcut=bandpass_config.lowcut_default,
            highcut=bandpass_config.highcut_default,
            channel=ch,
            fs=target_fs,
        )

        visualize_filter_cutoffs(
            df_base=df_max,
            session_number=session_number,
            lowcuts=bandpass_config.lowcut,
            highcuts=bandpass_config.highcut,
            base_lowcut=bandpass_config.lowcut_default,
            base_highcut=bandpass_config.highcut_default,
            order=bandpass_config.order_default,
            channel=ch,
            fs=target_fs,
        )
    
    #df_max = estimate_quality(df_max, MAX_CHANNELS, target_fs, estimate_quality_config) #maybe add for each graph???

def experiment_mpu_preprocess_values_session(
        df_mpu: pd.DataFrame,
        session_number: str,
        t_start: str,
        t_end: str
):
    # params
    time_column = _get_config().time_column
    target_fs = _get_config().target_fs
    bandpass_config: BandpassFilterConfig = _get_config().bandpass_filter

    df_mpu = resample_to_uniform(df_mpu, MPU_CHANNELS, target_fs, time_column, t_start=t_start, t_end=t_end)

    df_original = df_mpu.copy()

    for ch in MPU_CHANNELS:
        visualize_filter_orders(
            df=df_original,
            df_base=df_mpu,
            session_number=session_number,
            orders=bandpass_config.order,
            lowcut=bandpass_config.lowcut_default,
            highcut=bandpass_config.highcut_default,
            channel=ch,
            fs=target_fs,
        )

        visualize_filter_cutoffs(
            df_base=df_mpu,
            session_number=session_number,
            lowcuts=bandpass_config.lowcut,
            highcuts=bandpass_config.highcut,
            base_lowcut=bandpass_config.lowcut_default,
            base_highcut=bandpass_config.highcut_default,
            order=bandpass_config.order_default,
            channel=ch,
            fs=target_fs,
        )


def experiment_preprocess_values_all_sessions():
    # loop through all session folders in chronological order
    for session_number in list_sessions():
        df_max, df_mpu = load_session(session_number)

        time_column = _get_config().time_column
        t_start, t_end = get_common_time_range(df_max, df_mpu, time_col=time_column)

        experiment_max_preprocess_values_session(df_max, session_number, t_start=t_start, t_end=t_end)
        experiment_mpu_preprocess_values_session(df_mpu, session_number, t_start=t_start, t_end=t_end)
