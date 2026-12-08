import argparse
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.session_io import get_session_dir, list_sessions, load_session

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

def visualize_all_sessions():
    #loop through all session folders in chronological order
    for session_number in list_sessions():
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
