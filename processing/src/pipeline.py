from preprocessing.preprocessing import preprocess_all_sessions, preprocess_session
from experiments.preprocessing_values import experiment_preprocess_values_all_sessions, \
    experiment_preprocess_values_session
from feature_extraction.pipeline import extract_features_for_all_sessions, extract_features_for_session
from visualization.data_visualization import visualize_all_sessions, visualize_session
from validation.validation import validate_all_sessions, validate_session


def main():
    process_session("20261211_124830_837546")


def process_all():
    preprocess_all_sessions()
    validate_all_sessions()
    visualize_all_sessions()

    experiment_preprocess_values_all_sessions()
    extract_features_for_all_sessions()


def process_session(session_number: str):
    preprocess_session(session_number)
    validate_session(session_number)
    visualize_session(session_number)

    experiment_preprocess_values_session(session_number)
    result = extract_features_for_session(session_number)
    print(result)


if __name__ == "__main__":
    main()
