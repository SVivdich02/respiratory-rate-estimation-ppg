import csv
import json
from pathlib import Path

import pandas as pd

from utils.df_utils import clip_to_reference_t_pc_ms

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


def _load_clipped_session(session_number: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    session_dir = get_session_dir(session_number)

    df_max = pd.read_csv(session_dir / f"max_{session_number}.csv")
    df_mpu = pd.read_csv(session_dir / f"mpu_{session_number}.csv")
    df_breathing = pd.read_csv(session_dir / f"breathing_data_{session_number}.csv")

    df_max_clipped = clip_to_reference_t_pc_ms(df_max, df_breathing, "max_t_pc_ms")
    df_mpu_clipped = clip_to_reference_t_pc_ms(df_mpu, df_breathing, "mpu_t_pc_ms")

    _save_df_to_csv(df_max_clipped, session_dir / f"max_clipped_{session_number}.csv")
    _save_df_to_csv(df_mpu_clipped, session_dir / f"mpu_clipped_{session_number}.csv")

    first_time = min(df_max_clipped["max_t_ms"].iloc[0], df_mpu_clipped["mpu_t_ms"].iloc[0])
    df_max_clipped["t_s"] = (df_max_clipped["max_t_ms"] - first_time) / 1000
    df_mpu_clipped["t_s"] = (df_mpu_clipped["mpu_t_ms"] - first_time) / 1000

    return df_max_clipped, df_mpu_clipped, df_breathing


# todo Sofia: rewrite it
def load_session(session_number: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    session_dir = get_session_dir(session_number)

    max_clipped_path = session_dir / f"max_clipped_{session_number}.csv"
    if not max_clipped_path.exists():
        return _load_clipped_session(session_number)

    df_max = pd.read_csv(session_dir / f"max_clipped_{session_number}.csv")
    df_mpu = pd.read_csv(session_dir / f"mpu_clipped_{session_number}.csv")
    df_breathing = pd.read_csv(session_dir / f"breathing_data_{session_number}.csv")

    first_time = min(df_max["max_t_ms"].iloc[0], df_mpu["mpu_t_ms"].iloc[0])
    df_max["t_s"] = (df_max["max_t_ms"] - first_time) / 1000
    df_mpu["t_s"] = (df_mpu["mpu_t_ms"] - first_time) / 1000

    return df_max, df_mpu, df_breathing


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


def save_breathing_intervals(session_number: str, intervals: list[dict]):
    session_dir = get_session_dir(session_number)
    output_path = session_dir / f"breathing_data_original_intervals_{session_number}.json"
    output_path.write_text(json.dumps(intervals, indent=2), encoding="utf-8")
    print(f"Saved: {output_path}")


def load_breathing_intervals(session_number: str) -> list[dict]:
    session_dir = get_session_dir(session_number)
    output_path = session_dir / f"breathing_data_original_intervals_{session_number}.json"
    return json.loads(output_path.read_text(encoding="utf-8"))


def save_rows_csv(session_number: str, filename: str, rows: list[dict]):
    session_dir = get_session_dir(session_number)
    file_path = session_dir / filename

    fieldnames = list(rows[0].keys())

    with open(file_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _save_df_to_csv(df: pd.DataFrame, output_path: Path) -> None:
    df.to_csv(output_path, index=False)
