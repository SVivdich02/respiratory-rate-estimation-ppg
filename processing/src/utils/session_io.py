import csv
import json
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "recorded_data"


def get_session_dir(session_number: str) -> Path:
    session_dir = DATA_DIR / f"session_{session_number}"

    if not session_dir.exists():
        raise FileNotFoundError(f"Session folder not found: {session_dir}")
    return session_dir


def create_session_dir(session_number: str) -> None:
    session_dir = DATA_DIR / f"session_{session_number}"
    session_dir.mkdir(parents=True, exist_ok=True)


def get_session_init_files_for_recording(session_number: str) -> tuple[Path, Path, Path, Path]:
    session_dir = get_session_dir(session_number)
    file_max = session_dir / f"max_{session_number}.csv"
    file_mpu = session_dir / f"mpu_{session_number}.csv"
    file_log = session_dir / f"log_{session_number}.log"
    file_start_meta = session_dir / f"start_meta_{session_number}.csv"
    return file_max, file_mpu, file_log, file_start_meta


def list_sessions() -> list[str]:
    return [
        folder.name.replace("session_", "")
        for folder in sorted(DATA_DIR.glob("session_*"))
        if folder.is_dir()
    ]


def load_session(session_number: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    session_dir = get_session_dir(session_number)
    df_max = pd.read_csv(session_dir / f"max_{session_number}.csv")
    df_mpu = pd.read_csv(session_dir / f"mpu_{session_number}.csv")

    first_time = min(df_max["max_t_ms"].iloc[0], df_mpu["mpu_t_ms"].iloc[0])
    df_max["t_s"] = (df_max["max_t_ms"] - first_time) / 1000
    df_mpu["t_s"] = (df_mpu["mpu_t_ms"] - first_time) / 1000

    """
    We are only interested in the part of the signal for which we know the breathing pattern.
    Since the program used to generate breathing tasks starts later, we trim the beginning
    of the recording from both max and mpu data
    """

    df_start_meta = pd.read_csv(session_dir / f"start_meta_{session_number}.csv")
    t_pc_ms_received_both_max_mpu = df_start_meta["t_pc_ms"].max()

    df_breathing_data = pd.read_csv(session_dir / f"breathing_data_{session_number}.csv")
    t_pc_ms_first_breathing_data = df_breathing_data["t_pc_ms"].iloc[0]

    t_pc_ms_no_breathing_data = t_pc_ms_first_breathing_data - t_pc_ms_received_both_max_mpu

    mask_to_drop_max = ((df_max["t_s"] * 1000.0) <= t_pc_ms_no_breathing_data)
    df_max = df_max[~mask_to_drop_max].copy()

    mask_to_drop_mpu = ((df_mpu["t_s"] * 1000.0) <= t_pc_ms_no_breathing_data)
    df_mpu = df_mpu[~mask_to_drop_mpu].copy()

    return df_max, df_mpu, df_breathing_data


def load_session_parquet(session_number: str, channel: str) -> pd.DataFrame:
    session_dir = get_session_dir(session_number)
    df = pd.read_parquet(session_dir / f"{channel}_{session_number}_pr.parquet", engine='pyarrow')
    return df


def load_session_breathing_data(session_number: str) -> pd.DataFrame:
    session_dir = get_session_dir(session_number)
    df = pd.read_csv(session_dir / f"breathing_data_{session_number}.csv")
    return df


def save_session_parquet(df, session_number: str, channel: str) -> None:
    session_dir = get_session_dir(session_number)
    df.to_parquet(session_dir / f"{channel}_{session_number}_pr.parquet", engine='pyarrow')


def save_session_validation_report(session_number: str, report: dict) -> None:
    output_path = get_session_dir(session_number) / f"validation_{session_number}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {output_path}")


def save_plot_html(session_number: str, filename: str, fig, type:str, folder: str | None = None) -> None:
    if type == "visualization":
        output_dir = get_session_dir(session_number) / "visualization"
    else:
        output_dir = get_session_dir(session_number) / "experiments"

    if folder:
        output_dir = output_dir / folder

    output_dir.mkdir(parents=True, exist_ok=True)

    if not filename.endswith(".html"):
        filename += ".html"

    output_path = output_dir / filename
    fig.write_html(output_path)
    print(f"Saved: {output_path}")


def save_txt_file(session_number: str, filename: str, content: str):
    session_dir = get_session_dir(session_number)
    output_path = session_dir / filename
    output_path.write_text(content, encoding="utf-8", newline="")
    print(f"Saved: {output_path}")


def save_rows_csv(session_number: str, filename: str, rows: list[dict]):
    session_dir = get_session_dir(session_number)
    file_path = session_dir / filename

    fieldnames = list(rows[0].keys())

    with open(file_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
