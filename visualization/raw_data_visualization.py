import pandas as pd
import argparse
import plotly.graph_objects as go
from pathlib import Path
from plotly.subplots import make_subplots

#finding root directory
ROOT_DIR = Path(__file__).resolve().parent.parent

def visualize_session(session_number):
    #load MPU and MAX data for the session
    session_dir = ROOT_DIR / "data" / f"session_{session_number}"

    df_max = pd.read_csv(session_dir / f"max_{session_number}.csv")
    df_mpu = pd.read_csv(session_dir / f"mpu_{session_number}.csv")

    #align both sensors to a shared time start
    first_time = min(df_max["t_ms"].iloc[0], df_mpu["t_ms"].iloc[0]) # maybe max to cut off the missing values?
    df_max["t_s"] = (df_max["t_ms"] - first_time) / 1000
    df_mpu["t_s"] = (df_mpu["t_ms"] - first_time) / 1000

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
    output_path = session_dir / f"plot_{session_number}.html"
    fig.write_html(output_path)
    print(f"Saved: {output_path}")

def visualize_all_sessions():
    #loop through all session folders in chronological order
    sessions_dir = ROOT_DIR / "data"

    for folder in sorted(sessions_dir.glob("session_*")):
        session_number = folder.name.replace("session_", "")
        visualize_session(session_number)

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