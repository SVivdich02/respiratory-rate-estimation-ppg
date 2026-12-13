from dataclasses import dataclass
import neurokit2 as nk

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.graph_objs import Figure

from preprocessing.config import WindowExtractionConfig


@dataclass
class WindowResult:
    window_idx: int
    start: float
    end: float
    channel: str
    sampling_rate: float
    timestamps: np.ndarray
    signal: np.ndarray
    target_signal: np.ndarray
    quality: np.ndarray
    peaks: np.ndarray
    troughs: np.ndarray

    @property
    def mean_quality(self) -> float:
        if len(self.quality) == 0 or np.all(np.isnan(self.quality)):
            return 0.0
        return float(np.nanmean(self.quality))

    @property
    def std_quality(self) -> float:
        if len(self.quality) == 0 or np.all(np.isnan(self.quality)):
            return 0.0
        return float(np.nanstd(self.quality))


def extract_windows(
        df: pd.DataFrame,
        time_column: str,
        sampling_rate: int,
        window_extraction_config: WindowExtractionConfig,
) -> list[WindowResult]:
    """Cuts the signal from df[channel] into window_length long windows with window_overlap overlap.
    Evaluates window quality (nk.rsp_quality) and calculates peaks and troughs (nk.rsp_findpeaks) for each window.
    """

    # params
    channel: str = window_extraction_config.channel
    window_length: int = window_extraction_config.window_length
    window_overlap: float = window_extraction_config.window_overlap
    min_samples: int = window_extraction_config.min_samples
    use_nk_clean: bool = window_extraction_config.use_nk_clean

    if not (0.0 <= window_overlap < 1.0):
        raise ValueError(f"window_overlap must be between 0 and 1, but got {window_overlap}")
    if window_length <= 0:
        raise ValueError(f"window_length must be greater than 0, but got {window_length}")

    t_full = df[time_column].to_numpy(dtype=float)
    signal_full = df[channel].to_numpy(dtype=float)

    if len(t_full) == 0:
        return []

    t_min = float(t_full[0])
    t_max = float(t_full[-1])
    step = float(window_length) * (1.0 - float(window_overlap))

    results: list[WindowResult] = []
    window_idx = 0
    window_start = t_min

    while window_start < t_max:
        window_end = window_start + float(window_length)
        mask = (t_full >= window_start) & (t_full < window_end)

        t_window = t_full[mask]
        signal_window = signal_full[mask]

        if len(signal_window) >= min_samples:
            if use_nk_clean:
                try:
                    target_signal_window = np.asanyarray(nk.rsp_clean(signal_window), dtype=float)
                except Exception:
                    # todo Sofia: add warning?
                    target_signal_window = signal_window.copy()
            else:
                target_signal_window = signal_window.copy()

            try:
                q_raw = nk.rsp_quality(target_signal_window, sampling_rate=sampling_rate)
                q_arr = np.asarray(q_raw, dtype=float).ravel()
                if len(q_arr) == 0:
                    q_arr = np.zeros(len(target_signal_window), dtype=float)
            except Exception:
                q_arr = np.zeros(len(target_signal_window), dtype=float)

            try:
                info = nk.rsp_findpeaks(target_signal_window, sampling_rate=sampling_rate)
                peaks = np.asarray(info.get("RSP_Peaks", []), dtype=int)
                troughs = np.asarray(info.get("RSP_Troughs", []), dtype=int)
            except Exception:
                # todo Sofia: add warning?
                peaks = np.asarray([], dtype=int)
                troughs = np.asarray([], dtype=int)

            peaks = peaks[(peaks >= 0) & (peaks < len(target_signal_window))]
            troughs = troughs[(troughs >= 0) & (troughs < len(target_signal_window))]
        else:
            target_signal_window = signal_window.copy()
            q_arr = np.zeros(len(target_signal_window), dtype=float)
            peaks = np.asarray([], dtype=int)
            troughs = np.asarray([], dtype=int)

        results.append(
            WindowResult(
                window_idx=window_idx,
                start=float(window_start),
                end=float(window_end),
                channel=channel,
                sampling_rate=sampling_rate,
                timestamps = t_window,
                signal = signal_window,
                target_signal = target_signal_window,
                quality = q_arr,
                peaks = peaks,
                troughs = troughs,
            )
        )

        window_idx += 1
        window_start += step

    return results


def plot_all_windows(
        df: pd.DataFrame,
        session_number: str,
        time_column: str,
        windows: list[WindowResult],
        window_extraction_config: WindowExtractionConfig,
) -> Figure:
    # params
    channel: str = window_extraction_config.channel
    bad_quality_threshold: float = window_extraction_config.bad_quality_threshold

    fig = go.Figure()

    t_full = df[time_column].to_numpy(dtype=float)
    signal_full = df[channel].to_numpy(dtype=float)

    # original signal trace
    fig.add_trace(
        go.Scatter(
            x=t_full,
            y=signal_full,
            mode="lines",
            name=f"Original ({channel})",
            line=dict(color="purple", width=1.5),
        )
    )

    blue_fills = ["rgba(30, 144, 255, 0.1)", "rgba(30, 144, 255, 0.5)"]
    blue_borders = ["dodgerblue", "mediumblue"]
    bad_fill = "rgba(220, 20, 60, 0.25)"
    bad_border = "crimson"

    all_target_x, all_target_y = [], [] # window.target_signal

    # flag whether the window.target_signal differed from the window.signal in at least one window
    has_target_diff = False

    all_peak_x, all_peak_y, all_peak_text = [], [], [] # all peaks
    all_trough_x, all_trough_y, all_trough_text = [], [], [] # all troughs

    y_top = float(np.nanmax(signal_full)) if len(signal_full) > 0 else 0.0 # needed to place window headers
    blue_idx = 0 # counter for alternating shades of blue for good quality windows

    for window in windows:
        is_bad = _is_bad_quality(window, bad_quality_threshold)
        if is_bad:
            fill_color = bad_fill
            line_color = bad_border
        else:
            fill_color = blue_fills[blue_idx % 2]
            line_color = blue_borders[blue_idx % 2]
            blue_idx += 1

        # painting the window
        fig.add_vrect(
            x0=window.start,
            x1=window.end,
            fillcolor=fill_color,
            layer="below",
            line_width=0,
        )

        # painting window boundaries
        for boundary_x in (window.start, window.end):
            fig.add_vline(
                x=boundary_x,
                line=dict(color=line_color, width=1.5, dash="dash"),
                layer="above",
            )

        quality_text = f"q={window.mean_quality:.2f}+-{window.std_quality:.2f}"
        n_peaks = len(window.peaks)
        header_text = f"Win{window.window_idx}<br>{quality_text}<br>peaks={n_peaks}"

        # painting the window header
        fig.add_annotation(
            x=(window.start + window.end) / 2.0,
            y=y_top,
            text=header_text,
            showarrow=False,
            yshift=12,
            font=dict(size=12, color=bad_border if is_bad else "black"),
            bgcolor=fill_color,
            bordercolor=line_color,
            borderwidth=1,
        )

        signals_match = (
            window.signal.shape == window.target_signal.shape
            and np.allclose(window.signal, window.target_signal, equal_nan=True)
        )

        if not signals_match and 0 < len(window.timestamps) == len(window.target_signal):
            has_target_diff = True
            all_target_x.extend(window.timestamps.tolist())
            all_target_y.extend(window.target_signal.tolist())
            all_target_x.append(None)
            all_target_y.append(None)

        n_target = len(window.target_signal)
        if 0 < n_target == len(window.timestamps):
            valid_peaks = window.peaks[(window.peaks >= 0) & (window.peaks < n_target)]
            if len(valid_peaks) > 0:
                all_peak_x.extend(window.timestamps[valid_peaks].tolist())
                all_peak_y.extend(window.target_signal[valid_peaks].tolist())
                all_peak_text.extend([f"Win{window.window_idx} | {quality_text} | peaks={n_peaks}"] * len(valid_peaks))

            n_troughs = len(window.troughs)
            valid_troughs = window.troughs[(window.troughs >= 0) & (window.troughs < n_target)]
            if len(valid_troughs) > 0:
                all_trough_x.extend(window.timestamps[valid_troughs].tolist())
                all_trough_y.extend(window.target_signal[valid_troughs].tolist())
                all_trough_text.extend([f"Win{window.window_idx} | {quality_text} | troughs={n_troughs}"] * len(valid_troughs))

    # if the target_signal differed from the original signal, we add a trace for the target_signal
    if has_target_diff:
        fig.add_trace(
            go.Scatter(
                x=all_target_x,
                y=all_target_y,
                mode="lines",
                name="Target signal (nk.rsp_findpeaks)",
                line=dict(color="purple", width=1.8),
            )
        )

    # painting the peaks
    fig.add_trace(
        go.Scatter(
            x=all_peak_x,
            y=all_peak_y,
            mode="markers",
            name="Peaks",
            text=all_peak_text,
            hovertemplate="t=%{x:.3f}s<br>val=%{y:.4f}<br>%{text}<extra></extra>",
            marker=dict(color="red", size=9, symbol="triangle-up"),
        )
    )

    # painting the troughs
    fig.add_trace(
        go.Scatter(
            x=all_trough_x,
            y=all_trough_y,
            mode="markers",
            name="Troughs",
            text=all_trough_text,
            hovertemplate="t=${x:.3f}s<br>val=%{y:.4f}<br>%{text}<extra></extra>",
            marker=dict(color="green", size=9, symbol="triangle-down"),
        )
    )

    session_label = session_number
    fig.update_layout(
        title=f"Session {session_label}: '{channel}' windows, quality, peaks and troughs",
        xaxis=dict(title=f"Time ({time_column})"),
        yaxis=dict(title=channel),
        hovermode="closest",
        template="plotly_white",
        margin=dict(t=110),
    )

    return fig


# todo Sofia: add 'std_threshold' and check for 'win.std_quality'
def _is_bad_quality(win: WindowResult, mean_threshold: float) -> bool:
    if len(win.quality) == 0 or np.all(np.isnan(win.quality)):
        return True
    return win.mean_quality < mean_threshold
