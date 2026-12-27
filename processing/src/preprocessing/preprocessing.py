from constants import MPU_NAME, MAX_NAME, MAX_CHANNELS, MPU_CHANNELS, BREATHING_NAME
from preprocessing.breathing.preprocessing_breathing import preprocess_breathing_session
from preprocessing.config import get_common_preprocessing_config
from preprocessing.max.preprocessing_max import preprocess_max_session
from preprocessing.mpu.preprocessing_mpu import preprocess_mpu_session
from preprocessing.common import get_common_time_range
from visualization.data_visualization import visualize_steps
from utils.session_io import list_sessions, load_session_base_state, save_session_pr_state


def preprocess_all_sessions():
    # loop through all session folders in chronological order
    for session_number in list_sessions():
        preprocess_session(session_number)


def preprocess_session(session_number: str):
    df_max, df_mpu, df_breathing = load_session_base_state(session_number)

    common_config = get_common_preprocessing_config()
    time_column = common_config.time_column
    target_fs = common_config.target_fs

    t_start, t_end = get_common_time_range(df_max, df_mpu, time_col=time_column)

    df_max_processed, steps = preprocess_max_session(df_max, time_column, target_fs, t_start, t_end)
    save_session_pr_state(df_max_processed, session_number, channel=MAX_NAME)
    if steps:
        for ch in MAX_CHANNELS:
            visualize_steps(session_number, steps, channel=ch, fs=target_fs)

    df_mpu_processed, df_mpu_interp, steps = preprocess_mpu_session(df_mpu, time_column, target_fs, t_start, t_end)
    save_session_pr_state(df_mpu_processed, session_number, channel=MPU_NAME)
    if steps:
        for ch in MPU_CHANNELS:
            visualize_steps(session_number, steps, channel=ch, fs=target_fs)

    df_breathing_processed = preprocess_breathing_session(df_breathing, df_mpu_interp, session_number, time_column, target_fs)
    save_session_pr_state(df_breathing_processed, session_number, channel=BREATHING_NAME)
