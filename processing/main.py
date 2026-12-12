from preprocessing.preprocessing_ppg import preprocess_all_ppg_sessions, preprocess_ppg_session
from preprocessing.preprocessing_mpu import preprocess_all_mpu_sessions, preprocess_mpu_session
from visualization.data_visualization import visualize_all_sessions, visualize_session
from validation.validation import validate_all_sessions, validate_session

def main():
    preprocess_ppg_session("20261211_124830_837546")
    preprocess_mpu_session("20261211_124830_837546")
    validate_session("20261211_124830_837546")
    visualize_session("20261211_124830_837546")

    preprocess_all_ppg_sessions()
    preprocess_all_mpu_sessions()
    validate_all_sessions()
    visualize_all_sessions()

if __name__ == "__main__":
    main()
