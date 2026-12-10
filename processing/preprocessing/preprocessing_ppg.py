import neurokit2 as nk

from utils.session_io import list_sessions, load_session, save_session_parquet
from preprocessing.preprocessing import resample_to_uniform, bandpass_filter, trim_edges, normalize

def invert_signal(df, channels):
    df_inv = df.copy()
    
    for channel in channels:
        df_inv[channel] = -df_inv[channel]

    return df_inv

def estimate_quality(df, channels=list[str], fs=100.0):
    if channels is None:
        channels = ["ir", "red"]

    for channel in channels:
        channel_clean = df[channel].to_numpy()

        df[f"{channel}_quality"] = nk.ppg_quality(
            channel_clean,
            sampling_rate=fs,
            method="templatematch"
        )

    return df

def preprocess_ppg_session(session_number):
    #load MPU and MAX data for the session
    df_max, _ = load_session(session_number)

    df_max = resample_to_uniform(df_max, ["ir", "red"])
    df_max = invert_signal(df_max, ["ir", "red"])
    df_max = bandpass_filter(df_max, ["ir", "red"], lowcut=0.1, highcut=10.0)
    df_max = trim_edges(df_max)
    df_max = normalize(df_max, ["ir", "red"])
    df_max = estimate_quality(df_max, ["ir", "red"])

    save_session_parquet(df_max, session_number, channel="max")

def preprocess_all_ppg_sessions():
    #loop through all session folders in chronological order
    for session_number in list_sessions():
        preprocess_ppg_session(session_number)