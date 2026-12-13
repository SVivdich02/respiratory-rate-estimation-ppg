from constants import MPU_NAME, MAX_NAME, MAX_CHANNELS, MPU_CHANNELS
from preprocessing.max.preprocessing_max import _get_config, preprocess_max_session
from preprocessing.mpu.preprocessing_mpu import preprocess_mpu_session
from preprocessing.common import get_common_time_range
from visualization.data_visualization import visualize_steps
from utils.session_io import list_sessions, load_session, save_plot_html, save_session_parquet


def preprocess_all_sessions():
    # loop through all session folders in chronological order
    for session_number in list_sessions():
        df_max, df_mpu = load_session(session_number)

        time_column = _get_config().time_column
        t_start, t_end = get_common_time_range(df_max, df_mpu, time_col=time_column)

        df_max_processed, steps, fs = preprocess_max_session(df_max, t_start, t_end)
        save_session_parquet(df_max_processed, session_number, channel=MAX_NAME)
        if steps:
            for ch in MAX_CHANNELS:
                visualize_steps(session_number, steps, channel=ch, fs=fs)

        # todo Sofia: save windows
        df_mpu_processed, windows, fig, steps, fs = preprocess_mpu_session(df_mpu, session_number, t_start=t_start, t_end=t_end)
        save_session_parquet(df_mpu_processed, session_number, channel=MPU_NAME)
        save_plot_html(session_number=session_number, fig=fig, filename=f"plot_windows_{MPU_NAME}_{session_number}.html", folder="windows_visualization", type="visualization")
        if steps:
            for ch in MPU_CHANNELS:
                visualize_steps(session_number, steps, channel=ch, fs=fs)