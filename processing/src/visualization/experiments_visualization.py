import numpy as np
from scipy import signal
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from preprocessing.common import bandpass_filter
from preprocessing.config import BandpassFilterConfig  # todo adjust import to match bandpass_filter's config class
from utils.session_io import save_plot_html


def visualize_filter_orders(df, df_base, session_number, orders, lowcut, highcut, channel, fs):
    fig = make_subplots(
        rows=3,
        cols=1,
        vertical_spacing=0.08,
        subplot_titles=[
            f"Filtered PPG ({channel}) — Orders {list(orders)} [{lowcut}-{highcut} Hz]",
            "Welch PSD",
            "Magnitude Response (effective sosfiltfilt, dB)",
        ],
    )

    for order in orders:
        bp_cfg = BandpassFilterConfig(order=order, lowcut=lowcut, highcut=highcut)
        df_filt = bandpass_filter(df_base, [channel], fs=fs, bandpass_config=bp_cfg)
        x = df_filt[channel].to_numpy()
        label = f"order={order}"

        fig.add_trace(
            go.Scattergl(x=df_filt["t_s"], y=x, mode="lines", name=label, legendgroup=label),
            row=1, col=1,
        )

        f_psd, Pxx = signal.welch(x, fs=fs, nperseg=min(len(x), int(8 * fs)))
        fig.add_trace(
            go.Scattergl(x=f_psd, y=Pxx, mode="lines", name=label, legendgroup=label, showlegend=False),
            row=2, col=1,
        )

        sos = signal.butter(order, [lowcut, highcut], fs=fs, output="sos", btype="bandpass")
        f_resp, h = signal.freqz_sos(sos, worN=4096, fs=fs)
        mag_db = 40 * np.log10(np.abs(h) + 1e-12)
        fig.add_trace(
            go.Scattergl(x=f_resp, y=mag_db, mode="lines", name=label, legendgroup=label, showlegend=False),
            row=3, col=1,
        )

    x_orig = df[channel].to_numpy()

    f_psd, Pxx = signal.welch(x_orig, fs=fs, nperseg=min(len(x_orig), int(8 * fs)))
    fig.add_trace(
        go.Scattergl(x=f_psd, y=Pxx, mode="lines", name="resampled", legendgroup="resampled", showlegend=False),
        row=2, col=1,
    )

    fig.update_xaxes(title_text="Time (s)", row=1, col=1)
    fig.update_yaxes(title_text="Amplitude", row=1, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", range=[0, 20], row=2, col=1)
    fig.update_yaxes(type="log", title_text="PSD", row=2, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", range=[0, 20], row=3, col=1)
    fig.update_yaxes(title_text="Magnitude (dB)", range=[-80, 5], row=3, col=1)

    fig.update_layout(
        height=1100,
        hovermode="x unified",
        template="plotly_white",
        title_text=f"Filter Order Comparison ({channel}) — Session {session_number}",
    )

    save_plot_html(
        session_number=session_number,
        fig=fig,
        filename=f"plot_orders_{channel}_{session_number}.html",
        folder="orders",
        type="experiments",
    )


def visualize_filter_cutoffs(df_base, session_number, lowcuts, highcuts, base_lowcut, base_highcut, order, channel, fs):
    fig = make_subplots(
        rows=4,
        cols=1,
        vertical_spacing=0.07,
        subplot_titles=[
            f"Lowcut sweep (highcut={base_highcut} Hz, order={order})",
            "Lowcut sweep — Welch PSD (0–2 Hz zoom)",
            f"Highcut sweep (lowcut={base_lowcut} Hz, order={order})",
            "Highcut sweep — Welch PSD (0–25 Hz)",
        ],
    )

    for lc in lowcuts:
        bp_cfg = BandpassFilterConfig(order=order, lowcut=lc, highcut=base_highcut)
        df_filt = bandpass_filter(df_base, [channel], fs=fs, bandpass_config=bp_cfg)
        x = df_filt[channel].to_numpy()
        label = f"lowcut={lc} Hz"

        fig.add_trace(
            go.Scattergl(x=df_filt["t_s"], y=x, mode="lines", name=label, legend="legend"),
            row=1, col=1,
        )
        f_psd, Pxx = signal.welch(x, fs=fs, nperseg=min(len(x), int(16 * fs)))
        fig.add_trace(
            go.Scattergl(x=f_psd, y=Pxx, mode="lines", name=label, legend="legend", showlegend=False),
            row=2, col=1,
        )

    for hc in highcuts:
        bp_cfg = BandpassFilterConfig(order=order, lowcut=base_lowcut, highcut=hc)
        df_filt = bandpass_filter(df_base, [channel], fs=fs, bandpass_config=bp_cfg)
        x = df_filt[channel].to_numpy()
        label = f"highcut={hc} Hz"

        fig.add_trace(
            go.Scattergl(x=df_filt["t_s"], y=x, mode="lines", name=label, legend="legend2"),
            row=3, col=1,
        )
        f_psd, Pxx = signal.welch(x, fs=fs, nperseg=min(len(x), int(8 * fs)))
        fig.add_trace(
            go.Scattergl(x=f_psd, y=Pxx, mode="lines", name=label, legend="legend2", showlegend=False),
            row=4, col=1,
        )

    fig.update_xaxes(matches="x", row=3, col=1)
    fig.update_xaxes(title_text="Time (s)", row=1, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", range=[0, 2.0], row=2, col=1)
    fig.update_yaxes(type="log", title_text="PSD", row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=3, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", range=[0, 25.0], row=4, col=1)
    fig.update_yaxes(type="log", title_text="PSD", row=4, col=1)

    fig.update_layout(
        height=1400,
        hovermode="x unified",
        template="plotly_white",
        title_text=f"Filter Cutoffs Comparison ({channel}) — Session {session_number}",
        legend=dict(y=fig.layout.yaxis.domain[1], yanchor="top", title="Lowcuts"),
        legend2=dict(y=fig.layout.yaxis3.domain[1], yanchor="top", title="Highcuts"),
    )

    save_plot_html(
        session_number=session_number,
        fig=fig,
        filename=f"plot_cutoffs_{channel}_{session_number}.html",
        folder="cutoffs",
        type="experiments",
    )
