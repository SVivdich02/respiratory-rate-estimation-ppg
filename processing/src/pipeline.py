from src.preprocessing.preprocessing import preprocess_all_sessions
from visualization.data_visualization import visualize_all_sessions
from validation.validation import validate_all_sessions


def main():
    preprocess_all_sessions()
    validate_all_sessions()
    visualize_all_sessions()


if __name__ == "__main__":
    main()
