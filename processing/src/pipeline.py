from experiments.mpu_channels_comparison import compare_channels_mpu
from preprocessing.preprocessing_ppg import preprocess_all_ppg_sessions
from preprocessing.preprocessing_mpu import preprocess_all_mpu_sessions
from visualization.data_visualization import visualize_all_sessions
from validation.validation import validate_all_sessions


def main():
    preprocess_all_ppg_sessions()
    preprocess_all_mpu_sessions()
    validate_all_sessions()
    visualize_all_sessions()

    compare_channels_mpu("20261211_124830_837546")


if __name__ == "__main__":
    main()
