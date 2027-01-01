import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.session_io import save_plot_html, load_window


def plot_window(session_number: str, folder: str, filename: str) -> None:
    df: pd.DataFrame = load_window(session_number, folder, filename)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.5, 0.25, 0.25],
        subplot_titles=(
            "Breathing Guide and MPU",
            "Red",
            "IR",
        ),
    )

    # sine_val, a_z, peaks
    fig.add_trace(
        go.Scatter(
            x=df["t_s"],
            y=df["sine_val"],
            name="sine_val",
            mode="lines",
            line=dict(color="purple", width=1.8),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df["t_s"],
            y=df["a_z"],
            name="a_z",
            mode="lines",
            line=dict(color="darkblue", width=1.8),
        ),
        row=1,
        col=1,
    )

    peaks_df = df[df["peak"] == 1]
    fig.add_trace(
        go.Scatter(
            x=peaks_df["t_s"],
            y=peaks_df["sine_val"],
            name="peak",
            mode="markers",
            marker=dict(color="red", size=7, symbol="circle"),
        ),
        row=1,
        col=1,
    )

    # red
    fig.add_trace(
        go.Scatter(
            x=df["t_s"],
            y=df["red"],
            name="red",
            mode="lines",
            line=dict(color="darkgreen", width=1.5),
        ),
        row=2,
        col=1,
    )

    # ir
    fig.add_trace(
        go.Scatter(
            x=df["t_s"],
            y=df["ir"],
            name="ir",
            mode="lines",
            line=dict(color="darkred", width=1.5),
        ),
        row=3,
        col=1,
    )

    # sub_label
    label_colors = {
        "normal": "rgba(179, 226, 205, 0.16)",
        "rapid": "rgba(253, 205, 172, 0.16)",
        "infrequent": "rgba(241, 226, 204, 0.16)",
    }
    default_color = "rgba(203, 213, 232, 0.16)"

    block_id = (df["sub_label"] != df["sub_label"].shift()).cumsum()
    legend_added = set()

    for _, group in df.groupby(block_id, sort=False):
        label = str(group["sub_label"].iloc[0])
        x0 = float(group["t_s"].iloc[0])
        x1 = float(group["t_s"].iloc[-1])

        fill_color = label_colors.get(label, default_color)

        fig.add_vrect(
            x0=x0,
            x1=x1,
            row=1,
            col=1,
            fillcolor=fill_color,
            line_width=0,
            layer="below",
        )

        if label not in legend_added:
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    name=f"sub_label: {label}",
                    mode="markers",
                    marker=dict(size=12, symbol="square", color=fill_color),
                    showlegend=True,
                ),
                row=1,
                col=1,
            )
            legend_added.add(label)

    fig.update_xaxes(tickformat=".6f", row=1, col=1)
    fig.update_xaxes(tickformat=".6f", row=2, col=1)
    fig.update_xaxes(title_text="t_s", row=3, col=1, tickformat=".6f")

    fig.update_yaxes(title_text="value", row=1, col=1)
    fig.update_yaxes(title_text="red", row=2, col=1)
    fig.update_yaxes(title_text="ir", row=3, col=1)

    fig.update_layout(
        height=950,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )

    save_plot_html(session_number=session_number, fig=fig,
                   filename=f"plot_window_{session_number}.html",
                   folder="window_visualization", type="visualization")
