import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan

import pandas as pd
from dotmap import DotMap

from pyPPG import PPG, Fiducials
from pyPPG.preproc import Preprocess
from pyPPG.fiducials import FpCollection
from pyPPG.biomarkers import BmCollection
from utils.session_io import list_sessions, load_session_parquet, save_session_parquet

SELECTED_BIOMARKERS = [
    "Tsp",      # t1
    "Tpi",      # tpi
    "Tsp/Asp",  # t1/x
    "Tu",       # tv1
    "Tv",       # tv2
    "Tb",       # ta2
    "Av/Au",    # v2/v1
    "Ab/Aa",    # a2/a1
]


def extract_pyppg_biomarkers(
    session_number: str,
    channel: str = "ir",
    fs: int = 100,
    features=SELECTED_BIOMARKERS,
):
    df = load_session_parquet(session_number, channel="max")
    sig = df[channel].to_numpy(dtype=float)

    s = DotMap()
    s.v = sig
    s.fs = fs
    s.start_sig = 0
    s.end_sig = len(sig)
    s.name = f"session_{session_number}_{channel}"

    # 1. Препроцессинг (сигнал уже отфильтрован, поэтому filtering=False)
    sm_wins = {"ppg": 50, "vpg": 10, "apg": 10, "jpg": 10}
    s.filtering = False
    s.fL, s.fH, s.order, s.sm_wins = 0.1, 10.0, 4, sm_wins

    prep = Preprocess(fL=s.fL, fH=s.fH, order=s.order, sm_wins=s.sm_wins)
    s.ppg, s.vpg, s.apg, s.jpg = prep.get_signals(s=s)

    # 2. Настройка коррекции опорных точек
    corr_on = ["on", "dn", "dp", "v", "w", "f"]
    all_cols = ["on", "sp", "dn", "dp", "u", "v", "w", "a", "b", "c", "d", "e", "f", "p1", "p2"]
    correction = pd.DataFrame(False, index=[0], columns=all_cols)
    correction.loc[0, corr_on] = True
    s.correction = correction

    s_ppg = PPG(s=s, check_ppg_len=True)
    fpex = FpCollection(s=s_ppg)
    fiducials_df = fpex.get_fiducials(s=s_ppg)
    fp = Fiducials(fp=fiducials_df)

    bmex = BmCollection(s=s_ppg, fp=fp)
    _, bm_vals = bmex.get_biomarkers(get_stat=False)

    all_bm = pd.concat(bm_vals.values(), axis=1)

    missing = [col for col in features if col not in all_bm.columns]
    if missing:
        print(f"Warning — not found in pyPPG output: {missing}")
        print(f"Available columns: {list(all_bm.columns)}")

    bm_df = all_bm[[col for col in features if col in all_bm.columns]].copy()

    t_offset = df["t_s"].iloc[0] if "t_s" in df.columns else 0.0
    beat_samples = all_bm["TimeStamp"].iloc[:, 0].to_numpy(dtype=float)
    beat_time = (beat_samples / fs) + t_offset
    bm_df.insert(0, "t_s", beat_time)

    save_session_parquet(bm_df, session_number, f"biomarkers_{channel}")

def extract_all_biomarkers():
    #loop through all session folders in chronological order
        for session_number in list_sessions():
            extract_pyppg_biomarkers(session_number)