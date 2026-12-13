from scipy import signal
import numpy as np
import pandas as pd


def resample_to_uniform(df, channels, target_fs=100.0, time_col="t_s") -> pd.DataFrame:
    t_uniform = np.arange(df[time_col].iloc[0], df[time_col].iloc[-1], 1.0/ target_fs)

    df_uniform = pd.DataFrame({time_col: t_uniform})

    for channel in channels:
        df_uniform[channel] = np.interp(t_uniform, df[time_col], df[channel])

    return df_uniform


#TODO: test different order values
def bandpass_filter(df, channels, lowcut=0.1, highcut=10.0, fs=100.0, order=4):
    df_filtered = df.copy()

    sos = signal.butter(order, [lowcut, highcut], fs=fs, output="sos", btype="bandpass")

    for channel in channels:
        df_filtered[channel] = signal.sosfiltfilt(sos, df[channel])

    return df_filtered


#TODO:think about resampling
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
