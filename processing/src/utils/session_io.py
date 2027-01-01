import csv
import json
from pathlib import Path

import pandas as pd

from constants import MAX_NAME, MPU_NAME, BREATHING_NAME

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


def get_session_init_files_for_recording(session_number: str) -> tuple[Path, Path, Path]:
    session_dir = get_session_dir(session_number)
    file_max = session_dir / f"max_{session_number}.csv"
    file_mpu = session_dir / f"mpu_{session_number}.csv"
    file_log = session_dir / f"log_{session_number}.log"
    return file_max, file_mpu, file_log


def list_sessions() -> list[str]:
    return [
        folder.name.replace("session_", "")
        for folder in sorted(DATA_DIR.glob("session_*"))
        if folder.is_dir()
    ]


def load_session_raw_state(session_number: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    session_dir = get_session_dir(session_number)
    df_max = pd.read_csv(session_dir / f"max_{session_number}.csv")
    df_mpu = pd.read_csv(session_dir / f"mpu_{session_number}.csv")
    df_breathing = pd.read_csv(session_dir / f"breathing_data_{session_number}.csv")
    return df_max, df_mpu, df_breathing


def load_session_base_state(session_number: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_max = _load_session_state_parquet(session_number, MAX_NAME, "base")
    df_mpu = _load_session_state_parquet(session_number, MPU_NAME, "base")
    df_breathing = _load_session_state_parquet(session_number, BREATHING_NAME, "base")
    return df_max, df_mpu, df_breathing


def load_session_pr_state(session_number: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_max = _load_session_state_parquet(session_number, MAX_NAME, "pr")
    df_mpu = _load_session_state_parquet(session_number, MPU_NAME, "pr")
    df_breathing = _load_session_state_parquet(session_number, BREATHING_NAME, "pr")
    return df_max, df_mpu, df_breathing


def load_session_pr_state_by_name(session_number: str, channel: str) -> pd.DataFrame:
    df = _load_session_state_parquet(session_number, channel, "pr")
    return df


def _load_session_state_parquet(session_number: str, channel: str, state: str) -> pd.DataFrame:
    session_dir = get_session_dir(session_number)
    df = pd.read_parquet(session_dir / f"{channel}_{session_number}_{state}.parquet", engine='pyarrow')
    return df


def save_session_base_state(df, session_number: str, channel: str) -> None:
    _save_session_state_parquet(df, session_number, channel, "base")


def save_session_pr_state(df, session_number: str, channel: str) -> None:
    _save_session_state_parquet(df, session_number, channel, "pr")


def _save_session_state_parquet(df, session_number: str, channel: str, state: str) -> None:
    session_dir = get_session_dir(session_number)
    df.to_parquet(session_dir / f"{channel}_{session_number}_{state}.parquet", engine='pyarrow')


def save_session_validation_report(session_number: str, report: dict) -> None:
    output_path = get_session_dir(session_number) / f"validation_{session_number}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {output_path}")


def save_session_validation_report_with_step(session_number: str, report: dict, step: str) -> None:
    output_path = get_session_dir(session_number) / f"validation_{session_number}_{step}.json"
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


def save_breathing_intervals(session_number: str, intervals: list[dict]):
    session_dir = get_session_dir(session_number)
    output_path = session_dir / f"breathing_data_original_intervals_{session_number}.json"
    output_path.write_text(json.dumps(intervals, indent=2), encoding="utf-8")
    print(f"Saved: {output_path}")


def save_rows_csv(session_number: str, filename: str, rows: list[dict]):
    session_dir = get_session_dir(session_number)
    file_path = session_dir / filename

    fieldnames = list(rows[0].keys())

    with open(file_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_window(session_number: str, window_id: str, is_valid: bool, df: pd.DataFrame):
    session_dir = get_session_dir(session_number)
    folder = "valid_windows" if is_valid else "invalid_windows"
    output_dir = session_dir / folder
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_dir / f"win_{window_id}.parquet", engine='pyarrow')


def load_valid_windows(session_number: str) -> list[pd.DataFrame]:
    valid_dir = get_session_dir(session_number) / "valid_windows"
    files = sorted(valid_dir.glob("*.parquet"))
    return [pd.read_parquet(path, engine='pyarrow') for path in files]


def load_window(session_number: str, folder: str, filename: str) -> pd.DataFrame:
    path = get_session_dir(session_number) / folder / filename
    return pd.read_parquet(path, engine='pyarrow')
