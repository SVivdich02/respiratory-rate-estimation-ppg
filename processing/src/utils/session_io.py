import json
from pathlib import Path
from typing import Any

import pandas as pd
from plotly.graph_objs import Figure

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "recorded_data"


def get_session_dir(session_number: str) -> Path:
    session_dir = DATA_DIR / f"session_{session_number}"

    if not session_dir.exists():
        raise FileNotFoundError(f"Session folder not found: {session_dir}")
    return session_dir


def list_sessions() -> list[str]:
    return [
        folder.name.replace("session_", "")
        for folder in sorted(DATA_DIR.glob("session_*"))
        if folder.is_dir()
    ]


def load_session(session_number: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    session_dir = get_session_dir(session_number)
    df_max = pd.read_csv(session_dir / f"max_{session_number}.csv")
    df_mpu = pd.read_csv(session_dir / f"mpu_{session_number}.csv")

    first_time = min(df_max["max_t_ms"].iloc[0], df_mpu["mpu_t_ms"].iloc[0])
    df_max["t_s"] = (df_max["max_t_ms"] - first_time) / 1000
    df_mpu["t_s"] = (df_mpu["mpu_t_ms"] - first_time) / 1000

    return df_max, df_mpu


def load_session_parquet(session_number: str, channel: str) -> pd.DataFrame:
    session_dir = get_session_dir(session_number)
    df = pd.read_parquet(session_dir / f"{channel}_{session_number}_pr.parquet", engine='pyarrow')
    return df


def save_session_parquet(df, session_number: str, channel: str) -> None:
    session_dir = get_session_dir(session_number)
    df.to_parquet(session_dir / f"{channel}_{session_number}_pr.parquet", engine='pyarrow')


def save_session_validation_report(session_number: str, report: dict[str, Any]) -> None:
    output_path = get_session_dir(session_number) / f"validation_{session_number}.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {output_path}")

def save_plot_html(session_number: str, filename: str, fig, type:str, folder: str | None = None) -> Path:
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
