import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal

from constants import MAX_NAME, MPU_NAME, BREATHING_NAME, MPU_CHANNELS
from utils.session_io import list_sessions, load_session, load_session_parquet, save_plot_html, \
    load_session_breathing_data


def visualize_raw_session(session_number):
    # load MPU and MAX data for the session
    df_max, df_mpu, _ = load_session(session_number)

    plots = {
        "Red": (df_max, ["red"]),
        "IR": (df_max, ["ir"]),
        "Accelerometer":(df_mpu ,["a_x", "a_y", "a_z"]),
        "Gyroscope": (df_mpu, ["g_x", "g_y", "g_z"]),
    }

    # create figure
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

    # save interactive plot to the session folder
    save_plot_html(session_number=session_number, fig=fig, filename=f"plot_{session_number}.html", folder="raw_session_visualization", type="visualization")


def visualize_processed_session(session_number, channel):
    df = load_session_parquet(session_number, channel)

    if channel == MAX_NAME:
        plots = {
            "Red": (df, ["red", "red_quality_templatematch", "red_quality_ho2025"]),
            "IR": (df, ["ir", "ir_quality_templatematch", "ir_quality_ho2025"]),
        }
    else:
        plots = {
            "a_x": (df, ["a_x", "a_x_quality_templatematch"]),
            "a_y": (df, ["a_y", "a_y_quality_templatematch"]),
            "a_z": (df, ["a_z", "a_z_quality_templatematch"]),
            "g_x": (df, ["g_x", "g_x_quality_templatematch"]),
            "g_y": (df, ["g_y", "g_y_quality_templatematch"]),
            "g_z": (df, ["g_z", "g_z_quality_templatematch"]),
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

    save_plot_html(session_number=session_number, fig=fig, filename=f"plot_processed_{channel}_{session_number}.html", folder="processed_session_visualization", type="visualization")


def visualize_steps(session_number, steps: dict, channel, fs):
    step_names = list(steps.keys())
    total_rows = len(step_names) + 1 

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

        if row_number > 1:
            fig.update_xaxes(matches="x", row=row_number, col=1)

        y_top = fig.layout[yaxis_name].domain[1]; fig.update_layout({legend_name: dict(y=y_top, yanchor="top", title=name)})

    psd_row = total_rows
    psd_legend = f"legend{psd_row}"
    psd_yaxis = f"yaxis{psd_row}"

    for key in ["1_resampled", "3_bandpass", "2_bandpass"]:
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

    save_plot_html(session_number=session_number, fig=fig, filename=f"plot_steps_{channel}_{session_number}.html", folder="steps_session_visualization", type="visualization")


def visualize_raw_and_processed_breathing_session(session_number):
    df_breathing_raw = load_session_breathing_data(session_number)
    df_breathing = load_session_parquet(session_number, BREATHING_NAME)

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=df_breathing_raw["t_pc_ms"],
            y=df_breathing_raw["sine_val"],
            mode="lines",
            name="Raw breathing: sine_val",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=df_breathing["t_pc_ms"],
            y=df_breathing["sine_val"],
            mode="lines",
            name="Processed breathing: sine_val",
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title="Raw vs Processed Breathing",
        xaxis_title="Time (ms)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )

    fig.update_yaxes(title_text="sine_val (raw)", secondary_y=False)
    fig.update_yaxes(title_text="sine_val (processed)", secondary_y=True)

    save_plot_html(session_number=session_number, fig=fig, filename=f"plot_raw_and_processed_breathing_{session_number}.html",
                   folder="processed_session_visualization", type="visualization")


def visualize_mpu_and_processed_breathing_session(session_number):
    df_mpu = load_session_parquet(session_number, MPU_NAME)

    # todo Sofia: check and test
    df_mpu["a_z"] = -df_mpu["a_z"]

    df_breathing = load_session_parquet(session_number, BREATHING_NAME)

    colors = {
        "warm-up": "rgba(253, 205, 172, 0.35)",
        "task": "rgba(230, 245, 201, 0.35)",
        "rest": "rgba(179, 226, 205, 0.35)"
    }

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    blocks = df_breathing["block_type"].fillna("unknown")
    run_id = (blocks != blocks.shift()).cumsum()

    for _, grp in df_breathing.groupby(run_id, sort=False):
        btype = grp["block_type"].iloc[0]
        if btype not in colors:
            continue

        x0 = grp["t_pc_ms"].iloc[0]
        x1 = grp["t_pc_ms"].iloc[-1]

        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor=colors[btype],
            opacity=1.0,
            layer="below",
            line_width=0,
            annotation_text=f"{btype}",
            annotation_position="top",
            annotation_font_size=11,
        )

    # todo Sofia: rewrite
    for col in ["a_z"]:
        fig.add_trace(
            go.Scatter(
                x=df_mpu["mpu_t_pc_ms"],
                y=df_mpu[col],
                mode="lines",
                name=f"MPU: {col}",
            ),
            secondary_y=False,
        )

    fig.add_trace(
        go.Scatter(
            x=df_breathing["t_pc_ms"],
            y=df_breathing["sine_val"],
            mode="lines",
            name="Breathing processed: sine_val",
        ),
        secondary_y=True,
    )

    peaks_df = df_breathing[df_breathing["peak"] == 1]
    fig.add_trace(
        go.Scatter(
            x=peaks_df["t_pc_ms"],
            y=peaks_df["sine_val"],
            mode="markers",
            name="Peaks",
            marker=dict(
                size=8,
                color="red",
                symbol="circle",
                line=dict(width=1, color="white"),
            ),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title="MPU vs Breathing",
        xaxis_title="Time (ms)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )

    fig.update_yaxes(title_text="MPU values", secondary_y=False)
    fig.update_yaxes(title_text="Breathing sin values", secondary_y=True)

    save_plot_html(session_number=session_number, fig=fig, filename=f"plot_processed_mpu_and_breathing_{session_number}.html",
                   folder="processed_session_visualization", type="visualization")


def visualize_all_sessions():
    # loop through all session folders in chronological order
    for session_number in list_sessions():
        visualize_raw_and_processed_session(session_number)


def visualize_raw_and_processed_session(session_number: str):
    visualize_raw_session(session_number)
    visualize_processed_session(session_number, MAX_NAME)
    visualize_processed_session(session_number, MPU_NAME)
    visualize_mpu_and_processed_breathing_session(session_number)
    visualize_raw_and_processed_breathing_session(session_number)
