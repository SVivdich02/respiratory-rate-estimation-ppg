import argparse
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.session_io import get_session_dir, list_sessions, load_session, load_session_parquet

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
    output_path = get_session_dir(session_number) / f"plot_{session_number}.html"
    fig.write_html(output_path)
    print(f"Saved: {output_path}")

def visualize_processed_session(session_number, channel="max"):
    df_max = load_session_parquet(session_number, channel)

    if channel == "max":
        plots = {
            "Red": (df_max, ["red", "red_quality"]),
            "IR": (df_max, ["ir", "ir_quality"]),
        }
    else:
        plots = {
            "a_x": (df_max, ["a_x", "a_x_quality"]),
            "a_y": (df_max, ["a_y", "a_y_quality"]),
            "a_z": (df_max, ["a_z", "a_z_quality"]),
            "g_x": (df_max, ["g_x", "g_x_quality"]),
            "g_y": (df_max, ["g_y", "g_y_quality"]),
            "g_z": (df_max, ["g_z", "g_z_quality"]),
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

    output_path = get_session_dir(session_number) / f"plot_processed_{session_number}.html"
    fig.write_html(output_path)
    print(f"Saved: {output_path}")

def visualize_all_sessions():
    #loop through all session folders in chronological order
    for session_number in list_sessions():
        visualize_session(session_number)
        visualize_processed_session(session_number, "max")
        visualize_processed_session(session_number, "mpu")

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
