# respiratory-rate-estimation-ppg

This script loads raw PPG and IMU sensor data, syncs them by time, and saves an interactive HTML plot in each session folder.

## Structure
- `data/` – raw sensor CSV files grouped by session
- `utils/` – shared helpers for loading session files
- `visualization/` – script to generate interactive HTML plots

## Requirements
- pandas 3.1.2
- plotly 7.2.0
- numpy 2.5.5
- neurokit2 0.3.0
- pyarrow 26.0.1 (for parquet)

## Usage
```bash
# Activate virtual environment (macOS/Linux)
source .venv/bin/activate

# Visualize a single session
python visualization/raw_data_visualization.py <session_number>

# Visualize all sessions
python visualization/raw_data_visualization.py