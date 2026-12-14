from functools import lru_cache
import pandas as pd

from feature_extraction.config import FeatureConfig
from feature_extraction.models import MaxWindowResult, WindowResult
from feature_extraction.windowing import get_windows
from feature_extraction.ppg_features.ppg_feeatures_extract import extract_ppg_biomarkers_for_window
from feature_extraction.rsp_features.rsp_features_extract import extract_rsp_features_for_window
from utils.session_io import list_sessions, load_session_parquet


@lru_cache(maxsize=1)
def _get_config() -> FeatureConfig:
    return FeatureConfig()


def extract_features_for_session(
    df_mpu_processed: pd.DataFrame,
    df_max_processed: pd.DataFrame,
    config: FeatureConfig | None = None,
) -> list[WindowResult]:
    cfg = config or _get_config()

    raw_windows = get_windows(
        df_mpu=df_mpu_processed,
        df_max=df_max_processed,
        mpu_time_column=cfg.time_column,
        max_time_column=cfg.time_column,
        mpu_channel=cfg.mpu.channel,
        max_channel=cfg.max.channel,
        window_length=cfg.windowing.window_length,
        window_overlap=cfg.windowing.window_overlap,
    )

    results: list[WindowResult] = []
    for w in raw_windows:
        mpu_res = extract_rsp_features_for_window(
            timestamps=w.mpu_timestamps,
            signal=w.mpu_signal,
            channel=cfg.mpu.channel,
            fs=cfg.target_fs,
            use_nk_clean=cfg.mpu.use_nk_clean,
            min_samples=cfg.mpu.min_samples,
        )

        ppg_biomarkers = extract_ppg_biomarkers_for_window(
            ppg_signal=w.max_signal,
            fs=cfg.target_fs,
            use_nk_clean=cfg.max.use_nk_clean,
            min_samples=cfg.max.min_samples,
        )
        max_res = MaxWindowResult(
            channel=cfg.max.channel,
            sampling_rate=cfg.target_fs,
            timestamps=w.max_timestamps,
            signal=w.max_signal,
            ppg_biomarkers=ppg_biomarkers,
        )

        results.append(
            WindowResult(
                window_idx=w.window_idx,
                start=w.start,
                end=w.end,
                mpu=mpu_res,
                max=max_res,
            )
        )

    return results


def extract_features_for_all_sessions(
    config: FeatureConfig | None = None,
) -> dict[str, list[WindowResult]]:
    all_results: dict[str, list[WindowResult]] = {}
    for session_number in list_sessions():
        df_max = load_session_parquet(session_number=session_number, channel="max")
        df_mpu = load_session_parquet(session_number=session_number, channel="mpu")

        all_results[session_number] = extract_features_for_session(
            df_mpu_processed=df_mpu,
            df_max_processed=df_max,
            config=config,
        )
        print(all_results)

    return all_results