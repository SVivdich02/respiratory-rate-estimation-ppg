import pandas as pd

from preparation.raw_session_prep import prepare_all_sessions, prepare_session
from preprocessing.preprocessing import preprocess_all_sessions, preprocess_session
from experiments.preprocessing_values import experiment_preprocess_values_all_sessions, \
    experiment_preprocess_values_session
from feature_extraction.pipeline import extract_features_for_all_sessions, extract_features_for_session
from utils.session_io import load_session_pr_state, load_valid_windows
from validation.after_preprocessing import validate_after_preprocessing_all_sessions, \
    validate_after_preprocessing_session
from validation.before_preprocessing import validate_before_preprocessing_all_sessions, \
    validate_before_preprocessing_session
from visualization.data_visualization import visualize_all_sessions, visualize_session
from visualization.window_visualization import plot_window
from windowing.extraction import extract_windows


def main():
    session_number = "20261216_154430_772463"

    prepare_session(session_number)

    validate_before_preprocessing_session(session_number)
    preprocess_session(session_number)
    validate_after_preprocessing_session(session_number)
    extract_windows(session_number)

    df_max_processed, df_mpu_processed, df_breathing_processed = load_session_pr_state(session_number)
    valid_windows = load_valid_windows(session_number)

    plot_window(session_number, "valid_windows", "win_1_2700_5700_29_59.parquet")

    with pd.option_context(
            'display.max_columns', None,
            'display.width', None,
            'display.max_colwidth', None,
            'display.float_format', "{:.6f}".format
    ):
        print(df_max_processed.head(20))
        print("_______")
        print(df_mpu_processed.head(20))
        print("_______")
        print(df_breathing_processed.head(20))
        print("_______")
        print(valid_windows[0].head(20))


def process_all():
    prepare_all_sessions()

    validate_before_preprocessing_all_sessions()
    preprocess_all_sessions()
    validate_after_preprocessing_all_sessions()

    visualize_all_sessions()

    experiment_preprocess_values_all_sessions()
    extract_features_for_all_sessions()


def process_session(session_number: str):
    prepare_session(session_number)

    validate_before_preprocessing_session(session_number)
    preprocess_session(session_number)
    validate_after_preprocessing_session(session_number)

    visualize_session(session_number)

    experiment_preprocess_values_session(session_number)
    result = extract_features_for_session(session_number)
    print(result)


if __name__ == "__main__":
    main()
