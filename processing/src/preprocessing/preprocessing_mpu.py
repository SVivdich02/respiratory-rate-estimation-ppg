import neurokit2 as nk

from constants import MPU_CHANNELS, MPU_NAME
from utils.session_io import list_sessions, load_session, save_session_parquet
from preprocessing.preprocessing import resample_to_uniform, bandpass_filter, trim_edges, normalize
from preprocessing.extract_windows import extract_windows, plot_all_windows


def estimate_quality(df, channels: list[str], fs=100.0):
    for channel in channels:
        channel_clean = df[channel].to_numpy()

        df[f"{channel}_quality"] = nk.rsp_quality(
            channel_clean,
            sampling_rate=fs,
            method="templatematch",
        )

    return df


def preprocess_mpu_session(session_number):
    # load MPU and MAX data for the session
    _, df_mpu = load_session(session_number)

    # todo Sofia
    # df_mpu["a"] = np.sqrt(df_mpu["a_x"]**2+df_mpu["a_y"]**2+df_mpu["a_z"]**2)

    df_mpu = resample_to_uniform(df_mpu, MPU_CHANNELS)
    df_mpu = bandpass_filter(df_mpu, MPU_CHANNELS, lowcut=0.1, highcut=0.5)
    df_mpu = trim_edges(df_mpu)
    df_mpu = normalize(df_mpu, MPU_CHANNELS)
    df_mpu = estimate_quality(df_mpu, MPU_CHANNELS)

    windows = extract_windows(
        df=df_mpu,
        channel="a_z",
        time_column="t_s",
        window_length=60,
        window_overlap=0.1,
        sampling_rate=100,
        use_nk_clean=False,
    )

    plot_all_windows(
        df=df_mpu,
        session_number=session_number,
        channel="a_z",
        time_column="t_s",
        windows=windows,
        output_html=f"session_{session_number}_{MPU_NAME}_windows.html",
        bad_quality_threshold=0.95
    )

    save_session_parquet(df_mpu, session_number, channel=MPU_NAME)


def preprocess_all_mpu_sessions():
    # loop through all session folders in chronological order
    for session_number in list_sessions():
        preprocess_mpu_session(session_number)
