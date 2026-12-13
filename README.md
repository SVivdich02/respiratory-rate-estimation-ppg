# respiratory-rate-estimation-ppg


## Structure


## Requirements
This project uses **Python 3.11** because `pyPPG` relies on legacy dependencies and is incompatible with newer Python/Pandas versions.

All required packages are listed in `requirements.txt`. To install them without triggering `pyPPG`'s strict `scipy==1.9.1` dependency conflict, run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --no-deps -r requirements.txt
````

## Usage
