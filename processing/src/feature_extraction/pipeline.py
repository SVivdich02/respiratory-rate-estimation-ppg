import pandas as pd

from constants import MAX_NAME, MPU_NAME
from feature_extraction.config import MpuFeatureConfig, MaxFeatureConfig
from feature_extraction.models import MaxWindowResult, WindowResult
from feature_extraction.windowing import get_windows
from feature_extraction.ppg_features.ppg_feeatures_extract import extract_ppg_biomarkers_for_window
from feature_extraction.rsp_features.rsp_features_extract import extract_rsp_features_for_window
from utils.session_io import list_sessions, load_session_pr_state


def _extract_features_for_session(
    df_mpu_processed: pd.DataFrame,
    df_max_processed: pd.DataFrame,
    config_max: MaxFeatureConfig | None = None,
    config_mpu: MpuFeatureConfig | None = None,
) -> list[WindowResult]:
    cfg_max = config_max or MaxFeatureConfig()
    cfg_mpu = config_mpu or MpuFeatureConfig()

    mpu_cfg = cfg_mpu.mpu
    max_cfg = cfg_max.max

    raw_windows = get_windows(
        df_mpu=df_mpu_processed,
        df_max=df_max_processed,
        mpu_time_column=cfg_mpu.time_column,
        max_time_column=cfg_max.time_column,
        mpu_channel=mpu_cfg.channel,
        max_channel=max_cfg.channel,
        window_length=cfg_mpu.windowing.window_length,
        window_overlap=cfg_mpu.windowing.window_overlap,
    )

    results: list[WindowResult] = []
    for w in raw_windows:
        mpu_res = extract_rsp_features_for_window(
            timestamps=w.mpu_timestamps,
            signal=w.mpu_signal,
            channel=mpu_cfg.channel,
            fs=cfg_mpu.target_fs,
            min_samples=mpu_cfg.min_samples,
        )

        ppg_biomarkers = extract_ppg_biomarkers_for_window(
            ppg_signal=w.max_signal,
            fs=cfg_max.target_fs,
            min_samples=max_cfg.min_samples,
            maxFeatureConfig=cfg_max,
        )
        max_res = MaxWindowResult(
            channel=max_cfg.channel,
            sampling_rate=cfg_max.target_fs,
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


def extract_features_for_all_sessions() -> dict[str, list[WindowResult]]:
    all_results: dict[str, list[WindowResult]] = {}
    for session_number in list_sessions():
        all_results[session_number] = extract_features_for_session(session_number)
        print(all_results)
    return all_results


def extract_features_for_session(session_number: str) -> list[WindowResult]:
    df_max = load_session_pr_state(session_number=session_number, channel=MAX_NAME)
    df_mpu = load_session_pr_state(session_number=session_number, channel=MPU_NAME)

    config_max = MaxFeatureConfig()
    config_mpu = MpuFeatureConfig()

    return _extract_features_for_session(
        df_mpu_processed=df_mpu,
        df_max_processed=df_max,
        config_max=config_max,
        config_mpu=config_mpu,
    )
