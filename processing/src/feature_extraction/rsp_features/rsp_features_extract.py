import logging
import neurokit2 as nk
import numpy as np

from feature_extraction.models import MpuWindowResult

logger = logging.getLogger(__name__)


def extract_rsp_features_for_window(
    timestamps: np.ndarray,
    signal: np.ndarray,
    channel: str,
    fs: float,
    use_nk_clean: bool = False,
    min_samples: int = 10,
) -> MpuWindowResult:
    fs_int = int(round(fs))

    if len(signal) < min_samples:
        return MpuWindowResult(
            channel=channel,
            sampling_rate=fs,
            timestamps=timestamps,
            signal=signal,
            target_signal=signal.copy(),
            quality=np.zeros(len(signal), dtype=float),
            peaks=np.asarray([], dtype=int),
            troughs=np.asarray([], dtype=int),
        )

    if use_nk_clean:
        try:
            target_signal = np.asanyarray(
                nk.rsp_clean(signal, sampling_rate=fs_int),
                dtype=float,
            )
        except Exception as exc:
            logger.warning("nk.rsp_clean failed: %s", exc)
            target_signal = signal.copy()
    else:
        target_signal = signal.copy()

    try:
        q_raw = nk.rsp_quality(target_signal, sampling_rate=fs_int)
        quality = np.asarray(q_raw, dtype=float).ravel()
        if len(quality) == 0:
            quality = np.zeros(len(target_signal), dtype=float)
    except Exception as exc:
        logger.warning("nk.rsp_quality failed: %s", exc)
        quality = np.zeros(len(target_signal), dtype=float)

    try:
        info = nk.rsp_findpeaks(target_signal, sampling_rate=fs_int)
        peaks = np.asarray(info.get("RSP_Peaks", []), dtype=int)
        troughs = np.asarray(info.get("RSP_Troughs", []), dtype=int)
    except Exception as exc:
        logger.warning("nk.rsp_findpeaks failed: %s", exc)
        peaks = np.asarray([], dtype=int)
        troughs = np.asarray([], dtype=int)

    peaks = peaks[(peaks >= 0) & (peaks < len(target_signal))]
    troughs = troughs[(troughs >= 0) & (troughs < len(target_signal))]

    return MpuWindowResult(
        channel=channel,
        sampling_rate=fs,
        timestamps=timestamps,
        signal=signal,
        target_signal=target_signal,
        quality=quality,
        peaks=peaks,
        troughs=troughs,
    )