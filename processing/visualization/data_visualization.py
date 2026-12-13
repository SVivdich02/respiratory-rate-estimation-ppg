import argparse
import numpy as np
from scipy import signal
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from preprocessing.preprocessing import bandpass_filter
from utils.session_io import get_session_dir, list_sessions, load_session, load_session_parquet, save_plot_html

def visualize_biomarkers(session_number):
    # load MPU and MAX data for the session
    df_max = load_session_parquet(session_number, channel="biomarkers_ir")
    df_max_original = load_session_parquet(session_number, channel="max")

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

    n_rows = len(SELECTED_BIOMARKERS)

    # Fixed vertical range for the original IR signal (with 5% padding)
    ir_min, ir_max = df_max_original["ir"].min(), df_max_original["ir"].max()
    ir_pad = (ir_max - ir_min) * 0.05
    ir_range = [ir_min - ir_pad, ir_max + ir_pad]

    # Enable a secondary y-axis on every subplot
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.018,
        subplot_titles=list(SELECTED_BIOMARKERS),
        specs=[[{"secondary_y": True}] for _ in range(n_rows)],
    )

    for row_number, column_name in enumerate(SELECTED_BIOMARKERS, start=1):
        legend_name = "legend" if row_number == 1 else f"legend{row_number}"
        # With secondary_y=True, each row creates 2 y-axes (1, 3, 5, ... are primary)
        primary_idx = 2 * row_number - 1
        yaxis_name = "yaxis" if primary_idx == 1 else f"yaxis{primary_idx}"

        # Biomarker on primary y-axis (zoomable)
        fig.add_trace(
            go.Scattergl(
                x=df_max["t_s"],
                y=df_max[column_name],
                mode="lines",
                name=column_name,
                legend=legend_name,
            ),
            row=row_number,
            col=1,
            secondary_y=False,
        )

        # Original IR on secondary y-axis (fixed vertical scale)
        fig.add_trace(
            go.Scattergl(
                x=df_max_original["t_s"],
                y=df_max_original["ir"],
                opacity=0.4,
                line=dict(dash="dash"),
                mode="lines",
                name="Original IR",
                legend=legend_name,
            ),
            row=row_number,
            col=1,
            secondary_y=True,
        )

        y_top = fig.layout[yaxis_name].domain[1]
        fig.update_layout({
            legend_name: dict(y=y_top, yanchor="top", title=column_name)
        })

    # Lock all secondary y-axes to the fixed IR range and hide their gridlines
    fig.update_yaxes(
        range=ir_range,
        fixedrange=True,
        showgrid=False,
        secondary_y=True,
    )

    fig.update_layout(
        height=450 * n_rows,
        showlegend=True,
        hovermode="x unified",
        template="plotly_white",
        title_text=f"Session: {session_number}",
    )

    fig.update_xaxes(showticklabels=True, title_text="Time (s)")
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.01), row=n_rows, col=1)

    output_path = get_session_dir(session_number)
    save_plot_html(
        fig,
        output_path,
        filename=f"plot_biomarkers_{session_number}.html",
        folder="biomarkers_visualization",
    )


def visualize_session(session_number):
    #load MPU and MAX data for the session
    df_max, df_mpu = load_session(session_number)

    plots = {
        "Red": (df_max, ["red"]),
        "IR": (df_max, ["ir"]),
        "Accelerometer":(df_mpu ,["a_x", "a_y", "a_z"]),
        "Gyroscope": (df_mpu, ["g_x", "g_y", "g_z"]),
    }

    #create figure
    fig = make_subplots(
        rows=len(plots),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=list(plots.keys())
    )

    for row_number, (plot_name, (current_df, columns)) in enumerate(plots.items(), start=1):
        legend_name = "legend" if row_number == 1 else f"legend{row_number}"
        yaxis_name = "yaxis" if row_number == 1 else f"yaxis{row_number}"

        for column_name in columns:
            fig.add_trace(
                go.Scattergl(x=current_df["t_s"], y=current_df[column_name], mode="lines", name=column_name, legend=legend_name),
                    row=row_number,
                    col=1 
                )

        y_top = fig.layout[yaxis_name].domain[1]
        fig.update_layout({
            legend_name: dict(y=y_top, yanchor="top", title=plot_name)
        })

    fig.update_layout(height=450 * len(plots), showlegend=True, hovermode="x unified", template="plotly_white", title_text=f"Session: {session_number}")

    fig.update_xaxes(showticklabels=True, title_text="Time (s)")
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.04), row=len(plots), col=1)

    #save interactive plot to the session folder
    output_path = get_session_dir(session_number)
    save_plot_html(fig, output_path, filename=f"plot_{session_number}.html", folder="raw_session_visualization")

def visualize_filter_orders(df, df_base, session_number, orders=(1, 2, 3, 4, 5, 6, 7, 8), lowcut=0.1, highcut=10.0, channel="ir", fs=100.0):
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
        df_filt = bandpass_filter(df_base, [channel], lowcut=lowcut, highcut=highcut, fs=fs, order=order)
        x = df_filt[channel].to_numpy()
        label = f"order={order}"

        fig.add_trace(go.Scattergl(x=df_filt["t_s"], y=x, mode="lines", name=label, legendgroup=label), row=1, col=1)

        f_psd, Pxx = signal.welch(x, fs=fs, nperseg=min(len(x), int(8 * fs)))
        fig.add_trace(go.Scattergl(x=f_psd, y=Pxx, mode="lines", name=label, legendgroup=label, showlegend=False), row=2, col=1)

        sos = signal.butter(order, [lowcut, highcut], fs=fs, output="sos", btype="bandpass")
        f_resp, h = signal.freqz_sos(sos, worN=4096, fs=fs)
        mag_db = 40 * np.log10(np.abs(h) + 1e-12)
        fig.add_trace(go.Scattergl(x=f_resp, y=mag_db, mode="lines", name=label, legendgroup=label, showlegend=False), row=3, col=1)

    fig.add_trace(go.Scattergl(x=df["t_s"], y=x, mode="lines", name="resampled", legendgroup="resampled"), row=1, col=1)

    f_psd, Pxx = signal.welch(df[channel].to_numpy(), fs=fs, nperseg=min(len(x), int(8 * fs)))
    fig.add_trace(go.Scattergl(x=f_psd, y=Pxx, mode="lines", name="resampled", legendgroup="resampled_resampled", showlegend=False), row=2, col=1)
    
    fig.update_xaxes(title_text="Time (s)", row=1, col=1)
    fig.update_yaxes(title_text="Amplitude", row=1, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", range=[0, 20], row=2, col=1)
    fig.update_yaxes(type="log", title_text="PSD", row=2, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", range=[0, 20], row=3, col=1)
    fig.update_yaxes(title_text="Magnitude (dB)", range=[-80, 5], row=3, col=1)

    fig.update_layout(height=1100, hovermode="x unified", template="plotly_white", title_text=f"Filter Order Comparison ({channel}) — Session {session_number}")

    output_path = get_session_dir(session_number)
    save_plot_html(fig, output_path, filename=f"plot_orders_{channel}_{session_number}.html", folder="order_visualization")


def visualize_filter_cutoffs(
    df_base,
    session_number,
    lowcuts=(0.05, 0.1, 0.2, 0.5),
    highcuts=(5.0, 8.0, 10.0, 15.0),
    base_lowcut=0.1,
    base_highcut=10.0,
    order=4,
    channel="ir",
    fs=100.0,
):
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
        df_filt = bandpass_filter(df_base, [channel], lowcut=lc, highcut=base_highcut, fs=fs, order=order)
        x = df_filt[channel].to_numpy()
        label = f"lowcut={lc} Hz"

        fig.add_trace(go.Scattergl(x=df_filt["t_s"], y=x, mode="lines", name=label, legend="legend"), row=1, col=1)
        f_psd, Pxx = signal.welch(x, fs=fs, nperseg=min(len(x), int(16 * fs)))
        fig.add_trace(go.Scattergl(x=f_psd, y=Pxx, mode="lines", name=label, legend="legend", showlegend=False), row=2, col=1)

    for hc in highcuts:
        df_filt = bandpass_filter(df_base, [channel], lowcut=base_lowcut, highcut=hc, fs=fs, order=order)
        x = df_filt[channel].to_numpy()
        label = f"highcut={hc} Hz"

        fig.add_trace(go.Scattergl(x=df_filt["t_s"], y=x, mode="lines", name=label, legend="legend2"), row=3, col=1)
        f_psd, Pxx = signal.welch(x, fs=fs, nperseg=min(len(x), int(8 * fs)))
        fig.add_trace(go.Scattergl(x=f_psd, y=Pxx, mode="lines", name=label, legend="legend2", showlegend=False), row=4, col=1)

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

    output_path = get_session_dir(session_number)
    save_plot_html(fig, output_path, filename=f"plot_cutoffs_{channel}_{session_number}.html", folder="filter_visualization")

def visualize_processed_session(session_number, channel="max"):
    df_max = load_session_parquet(session_number, channel)

    plots = {
        "Red": (df_max, ["red", "red_quality"]),
        "IR": (df_max, ["ir", "ir_quality"]),
    }

    fig = make_subplots(
        rows=len(plots),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=list(plots.keys()),
        specs=[[{"secondary_y": True}] for _ in plots],
    )

    for row_number, (plot_name, (current_df, columns)) in enumerate(plots.items(), start=1):
        legend_name = "legend" if row_number == 1 else f"legend{row_number}"
        yaxis_name = "yaxis" if row_number == 1 else f"yaxis{2 * row_number - 1}"

        for column_name in columns:
            if column_name not in current_df.columns:
                continue

            is_quality = "quality" in column_name.lower()
            line_style = dict(dash="dot", width=1.2) if is_quality else dict(width=1.5)

            fig.add_trace(
                go.Scattergl(x=current_df["t_s"], y=current_df[column_name], mode="lines", name=column_name, legend=legend_name, line=line_style),
                row=row_number,
                col=1,
                secondary_y=is_quality,
            )

        if any("quality" in c.lower() and c in current_df.columns for c in columns):
            fig.update_yaxes(range=[0, 1.05], title_text="Quality", row=row_number, col=1, secondary_y=True)

        y_top = fig.layout[yaxis_name].domain[1]; fig.update_layout({legend_name: dict(y=y_top, yanchor="top", title=plot_name)})

    fig.update_layout(height=450 * len(plots), showlegend=True, hovermode="x unified", template="plotly_white", title_text=f"Processed Session: {session_number}")

    fig.update_xaxes(showticklabels=True, title_text="Time (s)")
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.04), row=len(plots), col=1)

    output_path = get_session_dir(session_number)
    save_plot_html(fig, output_path, filename=f"plot_processed_{session_number}.html", folder="processed_session_visualization")

def visualize_ppg_steps(session_number, steps: dict, channel="ir", fs=100.0):
    step_names = list(steps.keys())
    total_rows = len(step_names) + 1  # +1 ряд под Welch PSD

    fig = make_subplots(
        rows=total_rows,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.05,
        subplot_titles=step_names + [f"Welch PSD ({channel}): resampled vs bandpass"],
    )

    for row_number, name in enumerate(step_names, start=1):
        df_step = steps[name]
        legend_name = "legend" if row_number == 1 else f"legend{row_number}"
        yaxis_name = "yaxis" if row_number == 1 else f"yaxis{row_number}"

        fig.add_trace(
            go.Scattergl(x=df_step["t_s"], y=df_step[channel], mode="lines", name=f"{channel} ({name})", legend=legend_name),
            row=row_number,
            col=1,
        )

        # Синхронизируем ось X для всех временных графиков
        if row_number > 1:
            fig.update_xaxes(matches="x", row=row_number, col=1)

        y_top = fig.layout[yaxis_name].domain[1]; fig.update_layout({legend_name: dict(y=y_top, yanchor="top", title=name)})

    # Последний ряд: спектр мощности (Welch PSD) до и после bandpass-фильтра
    psd_row = total_rows
    psd_legend = f"legend{psd_row}"
    psd_yaxis = f"yaxis{psd_row}"

    for key in ["1_resampled", "3_bandpass"]:
        if key in steps:
            x = steps[key][channel].to_numpy()
            f, Pxx = signal.welch(x, fs=fs, nperseg=min(len(x), int(8 * fs)))
            fig.add_trace(
                go.Scattergl(x=f, y=Pxx, mode="lines", name=key, legend=psd_legend),
                row=psd_row,
                col=1,
            )

    fig.update_yaxes(type="log", title_text="PSD", row=psd_row, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", range=[0, 20], row=psd_row, col=1)
    y_top = fig.layout[psd_yaxis].domain[1]; fig.update_layout({psd_legend: dict(y=y_top, yanchor="top", title="PSD")})

    fig.update_layout(height=320 * total_rows, showlegend=True, hovermode="x unified", template="plotly_white", title_text=f"PPG Preprocessing Steps ({channel}) — Session {session_number}")
    fig.update_xaxes(title_text="Time (s)", row=len(step_names), col=1)

    output_path = get_session_dir(session_number)
    save_plot_html(fig, output_path, filename=f"plot_steps_{channel}_{session_number}.html", folder="steps_session_visualization")

def visualize_all_sessions():
    #loop through all session folders in chronological order
    for session_number in list_sessions():
        visualize_session(session_number)
        visualize_processed_session(session_number)
        visualize_biomarkers(session_number)

if __name__ == "__main__":
    #parse optional session ID from the command line
    parser = argparse.ArgumentParser()
    parser.add_argument("session", nargs="?", default=None, help="Session ID (omit to run all)")
    args = parser.parse_args()

    #run a single session if provided, otherwise run all
    if args.session is not None:
        visualize_session(args.session)
    else:
        visualize_all_sessions()
