from scipy import signal
import numpy as np
import pandas as pd

from preprocessing.config import TrimEdgesFilterConfig, BandpassFilterConfig

def get_common_time_range(
        df1: pd.DataFrame, 
        df2: pd.DataFrame,
        time_col:str
) -> tuple[float, float]:
    t_start = max(df1[time_col].iloc[0], df2[time_col].iloc[0])
    t_end = min(df1[time_col].iloc[-1], df2[time_col].iloc[-1])
    return t_start, t_end

def resample_to_uniform(
        df: pd.DataFrame,
        channels: list[str],
        target_fs: float,
        time_col: str,
        t_start: float, 
        t_end: float
) -> pd.DataFrame:
    t_uniform = np.arange(t_start, t_end, 1.0 / target_fs)

    df_uniform = pd.DataFrame({time_col: t_uniform})

    for channel in channels:
        df_uniform[channel] = np.interp(t_uniform, df[time_col], df[channel])

    return df_uniform


def bandpass_filter(
        df: pd.DataFrame,
        channels: list[str],
        fs: float,
        bandpass_config: BandpassFilterConfig
):
    # params
    order: int = bandpass_config.order
    lowcut: float = bandpass_config.lowcut
    highcut: float = bandpass_config.highcut

    df_filtered = df.copy()

    sos = signal.butter(order, [lowcut, highcut], fs=fs, output="sos", btype="bandpass")

    for channel in channels:
        df_filtered[channel] = signal.sosfiltfilt(sos, df[channel])

    return df_filtered


#TODO:think about resampling
def trim_edges(
        df: pd.DataFrame,
        fs: float,
        trim_edges_config: TrimEdgesFilterConfig
):
    # params
    trim_sec: float = trim_edges_config.trim_sec

    n_trim = int(trim_sec * fs)

    return df.iloc[n_trim:-n_trim].reset_index(drop=True)


def normalize(
        df: pd.DataFrame,
        channels: list[str],
):
    df_norm = df.copy()

    for channel in channels:
        mean = df[channel].mean()
        std = df[channel].std()

        if std > 0:
            df_norm[channel] = (df[channel] - mean) / std

    return df_norm
