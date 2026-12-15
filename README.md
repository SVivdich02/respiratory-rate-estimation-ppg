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
create virtual env:
```bash
# 1. Create the virtual environment with Python 3.11
python3.11 -m venv .venv

# 2. Activate it (macOS / Linux)
source .venv/bin/activate
```

dependancy installation:
```bash

# 1. Install everything except pyPPG
grep -v "^pyPPG" requirements.txt | pip install -r /dev/stdin

# 2. Install pyPPG without letting it downgrade scipy
pip install --no-deps pyPPG==1.0.73
````
