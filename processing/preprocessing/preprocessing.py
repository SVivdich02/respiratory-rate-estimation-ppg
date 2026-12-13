from scipy import signal
import numpy as np
import pandas as pd

def get_common_time_range(df1, df2, time_col="t_s"):
    t_start = max(df1[time_col].iloc[0], df2[time_col].iloc[0])
    t_end = min(df1[time_col].iloc[-1], df2[time_col].iloc[-1])
    return t_start, t_end


def resample_to_uniform(df, channels, target_fs=100.0, time_col="t_s", t_start=None, t_end=None) -> pd.DataFrame:
    if t_start is None:
        t_start = df[time_col].iloc[0]
    if t_end is None:
        t_end = df[time_col].iloc[-1]

    t_uniform = np.arange(t_start, t_end, 1.0 / target_fs)
    df_uniform = pd.DataFrame({time_col: t_uniform})

    for channel in channels:
        df_uniform[channel] = np.interp(t_uniform, df[time_col], df[channel])

    return df_uniform

def bandpass_filter(df, channels, lowcut=0.1, highcut=10.0, fs=100.0, order=4):
    df_filtered = df.copy()

    sos = signal.butter(order, [lowcut, highcut], fs=fs, output="sos", btype="bandpass")

    for channel in channels:
        df_filtered[channel] = signal.sosfiltfilt(sos, df[channel])

    return df_filtered

def trim_edges(df, trim_sec=2.0, fs=100.0):
    n_trim = int(trim_sec * fs)

    return df.iloc[n_trim:-n_trim].reset_index(drop=True)


def normalize(df, channels):
    df_norm = df.copy()

    for channel in channels:
        mean = df[channel].mean()
        std = df[channel].std()

        if std > 0:
            df_norm[channel] = (df[channel] - mean) / std

    return df_norm
