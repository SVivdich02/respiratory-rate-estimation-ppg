from preprocessing.preprocessing import preprocess_all_sessions
from experiments.preprocessing_values import experiment_preprocess_values_all_sessions
from feature_extraction.pipeline import extract_features_for_all_sessions
from visualization.data_visualization import visualize_all_sessions
from validation.validation import validate_all_sessions


def main():
    preprocess_all_sessions()
    validate_all_sessions()
    visualize_all_sessions()

    experiment_preprocess_values_all_sessions()
    extract_features_for_all_sessions()


if __name__ == "__main__":
    main()
