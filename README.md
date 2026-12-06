# respiratory-rate-estimation-ppg

This script loads raw PPG and IMU sensor data, syncs them by time, and saves an interactive HTML plot in each session folder. To start, activate `.venv` and run the script with a session number (or leave it blank to run all sessions).

## Requirements
- pandas 3.1.2
- plotly 7.2.0
- numpy 2.5.5

## Usage
```bash
# Activate virtual environment
source .venv/bin/activate (do we need to write it?)

# Visualize a single session
python visualization/raw_data_visualization.py <session_number>

# Visualize all sessions
python visualization/raw_data_visualization.py