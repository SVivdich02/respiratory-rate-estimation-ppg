import neurokit2 as nk

from visualization.data_visualization import visualize_filter_cutoffs, visualize_filter_orders, visualize_ppg_steps
from utils.session_io import list_sessions, load_session, save_session_parquet
from preprocessing.preprocessing import get_common_time_range, resample_to_uniform, bandpass_filter, trim_edges, normalize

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

def preprocess_ppg_session(
    session_number,
    plot_steps=True,
    plot_filter_analysis=True,
    orders=(1, 2, 3, 4, 5, 6, 7, 8),
    lowcuts=(0.05, 0.1, 0.2, 0.5, 1.0),
    highcuts=(1.25, 2.5, 5.0, 8.0, 10.0, 15.0, 20.0),
):
    df_max, df_mpu = load_session(session_number)
    t_start, t_end = get_common_time_range(df_max, df_mpu)
    df_max_2 = df_max.copy()

    steps = {}
    if plot_steps:
        steps["0_raw"] = df_max.copy()

    df_max = resample_to_uniform(df_max, ["ir", "red"], t_start=t_start, t_end=t_end)
    if plot_steps:
        steps["1_resampled"] = df_max.copy()

    df_max = invert_signal(df_max, ["ir", "red"])
    if plot_steps:
        steps["2_inverted"] = df_max.copy()


    if plot_filter_analysis:
        for ch in ["ir", "red"]:
            visualize_filter_orders(df_max_2, df_max, session_number, orders=orders, lowcut=0.1, highcut=10.0, channel=ch)
            visualize_filter_cutoffs(df_max, session_number, lowcuts=lowcuts, highcuts=highcuts, channel=ch)

    df_max = bandpass_filter(df_max, ["ir", "red"], lowcut=0.1, highcut=10.0, fs=6.0)
    if plot_steps:
        steps["3_bandpass"] = df_max.copy()

    df_max = trim_edges(df_max, fs=6.0)
    if plot_steps:
        steps["4_trimmed"] = df_max.copy()

    df_max = normalize(df_max, ["ir", "red"])
    if plot_steps:
        steps["5_normalized"] = df_max.copy()

    df_max = estimate_quality(df_max, ["ir", "red"], fs=6.0)

    if plot_steps:
        visualize_ppg_steps(session_number, steps, channel="ir")
        visualize_ppg_steps(session_number, steps, channel="red")

    save_session_parquet(df_max, session_number, channel="max")

def preprocess_all_ppg_sessions():
    #loop through all session folders in chronological order
    for session_number in list_sessions():
        preprocess_ppg_session(session_number)