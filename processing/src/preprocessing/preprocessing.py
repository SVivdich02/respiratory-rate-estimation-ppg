from constants import MPU_NAME, MAX_NAME
from src.preprocessing.max.preprocessing_max import preprocess_max_session
from src.preprocessing.mpu.preprocessing_mpu import preprocess_mpu_session
from utils.session_io import list_sessions, load_session, save_session_parquet, save_plot_windows


def preprocess_all_sessions():
    # loop through all session folders in chronological order
    for session_number in list_sessions():
        df_max, df_mpu = load_session(session_number)

        df_max_processed = preprocess_max_session(df_max)
        save_session_parquet(df_max_processed, session_number, channel=MAX_NAME)

        # todo Sofia: save windows
        df_mpu_processed, windows, fig = preprocess_mpu_session(df_mpu, session_number)
        save_session_parquet(df_mpu_processed, session_number, channel=MPU_NAME)
        save_plot_windows(session_number, channel=MPU_NAME, fig=fig)
