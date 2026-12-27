import argparse
import random
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from utils.session_io import save_txt_file, save_rows_csv

# breathing mode -> [min_HZ, max_HZ]
MODES: dict[str, list[float]] = {
    "infrequent": [0.1, 0.2],
    "normal":     [0.2, 0.34],
    "rapid":      [0.34, 0.5],
}

# duration of a single task (in seconds)
TASK_DURATION_MIN_SEC: int = 100
TASK_DURATION_MAX_SEC: int = 120

# duration of the rest period after a task (in seconds)
REST_DURATION_MIN_SEC: float = 30.0
REST_DURATION_MAX_SEC: float = 35.0
REST_HZ: float = 0.25

# duration of the warm-up period before a task (in seconds)
WARM_UP_DURATION_MIN_SEC: float = 12.0
WARM_UP_DURATION_MAX_SEC: float = 15.0

# the number of breathing modes (from MODES) to display within a single task (from 1 to 3)
MODES_PER_TASK_MIN: int = 2
MODES_PER_TASK_MAX: int = 3

# weights for breathing modes
WEIGHTS_MIN = 0.8
WEIGHTS_MAX = 1.2

# duration of the transition period between modes in a task (in seconds)
TRANSITION_DURATION_MIN_SEC: float = 10.0
TRANSITION_DURATION_MAX_SEC: float = 12.0

# duration of the session (in seconds)
TOTAL_DURATION_SEC: float = 480.0

# width of the visible X-axis window
X_HISTORY_SEC: float = 6.0


def _random_hz(bounds: list[float], rnd: random.Random) -> float:
    return rnd.uniform(float(bounds[0]), float(bounds[1]))


def _append_segment(
    total_duration_sec: float,
    segments: list[dict],
    start: float,
    duration: float,
    f0: float,
    f1: float,
    block_type: str,
    sub_label: str,
    next_task_duration: float | None = None,
) -> float:
    """Adds a segment and returns a new time value."""

    if start >= total_duration_sec or duration <= 1e-6:
        return start

    actual_duration = min(duration, total_duration_sec - start)

    if duration > 0 and abs(f1 - f0) > 1e-12:
        actual_f1 = f0 + (f1 - f0) * (actual_duration / duration)
    else:
        actual_f1 = f1

    segments.append({
        "start_s": start,
        "end_s": start + actual_duration,
        "f_start": f0,
        "f_end": actual_f1,
        "block_type": block_type,
        "sub_label": sub_label,
        "next_task_duration": next_task_duration,
    })

    return start + actual_duration


def build_session_schedule(
    total_duration_sec: float,
    modes: dict[str, list[float]],
    task_duration_min_sec: int,
    task_duration_max_sec: int,
    rest_duration_min_sec: float,
    rest_duration_max_sec: float,
    rest_hz: float,
    warm_up_duration_min_sec: float,
    warm_up_duration_max_sec: float,
    modes_per_task_min: int,
    modes_per_task_max: int,
    tr_duration_min_sec: float,
    tr_duration_max_sec: float,
    seed: int | None = None,
) -> list[dict]:
    """"
    Session: warm-up -> task -> rest -> warm-up -> task -> rest...

    The warm-up mirrors the pattern of the breathing mode that follows it,
    allowing the subject time to adjust their breathing to match that pattern.

    The rest allows the subject to breathe in an unrestricted manner, providing a break between tasks.
    """

    rnd = random.Random(seed)
    mode_names = list(modes.keys())
    n_modes = len(mode_names)

    min_modes = max(1, min(modes_per_task_min, n_modes))
    max_modes = max(min_modes, min(modes_per_task_max, n_modes))

    segments: list[dict] = []
    cur_t = 0.0

    while cur_t < total_duration_sec - 1e-6:
        # task
        task_duration = float(rnd.randint(int(task_duration_min_sec), int(task_duration_max_sec)))
        k_modes = rnd.randint(min_modes, max_modes)
        chosen_modes = rnd.sample(mode_names, k=k_modes)
        mode_frequencies = [_random_hz(modes[m_name], rnd) for m_name in chosen_modes]
        first_task_hz = mode_frequencies[0]

        # warm-up with the same frequency as the task that follows it
        wu_duration = rnd.uniform(float(warm_up_duration_min_sec), float(warm_up_duration_max_sec))
        cur_t = _append_segment(
            total_duration_sec,
            segments,
            cur_t,
            wu_duration,
            first_task_hz,
            first_task_hz,
            "warm-up",
            "warm-up",
            next_task_duration=task_duration,
        )

        if cur_t >= total_duration_sec - 1e-6:
            break

        # task
        task_end_target = min(total_duration_sec, cur_t + task_duration)
        actual_task_duration = task_end_target - cur_t

        n_transitions = max(0, k_modes - 1)
        tr_durations = [
            rnd.uniform(float(tr_duration_min_sec), float(tr_duration_max_sec))
            for _ in range(n_transitions)
        ]
        sum_tr = sum(tr_durations)
        usable_for_modes = max(1.0, actual_task_duration - sum_tr)

        weights = [rnd.uniform(WEIGHTS_MIN, WEIGHTS_MAX) for _ in range(k_modes)]
        w_sum = sum(weights)
        mode_durations = [usable_for_modes * (w / w_sum) for w in weights]

        task_cursor = cur_t
        for i in range(k_modes):
            if task_cursor >= task_end_target - 1e-6:
                break

            mode_duration = min(mode_durations[i], task_end_target - task_cursor)
            mode_hz = mode_frequencies[i]
            task_cursor = _append_segment(
                total_duration_sec,
                segments,
                task_cursor,
                mode_duration,
                mode_hz,
                mode_hz,
                "task",
                chosen_modes[i],
            )

            if i < n_transitions and task_cursor < task_end_target - 1e-6:
                tr_duration = min(tr_durations[i], task_end_target - task_cursor)
                f_from_hz = mode_frequencies[i]
                f_to_hz = mode_frequencies[i + 1]
                task_cursor = _append_segment(
                    total_duration_sec,
                    segments,
                    task_cursor,
                    tr_duration,
                    f_from_hz,
                    f_to_hz,
                    "task",
                    f"transition:{chosen_modes[i]}->{chosen_modes[i+1]}",
                )

        cur_t = task_cursor
        if cur_t >= total_duration_sec - 1e-6:
            break

        # rest
        rest_duration = rnd.uniform(float(rest_duration_min_sec), float(rest_duration_max_sec))
        cur_t = _append_segment(
            total_duration_sec,
            segments,
            cur_t,
            rest_duration,
            float(rest_hz),
            float(rest_hz),
            "rest",
            "rest",
        )

    return segments


def _format_sec_min(sec: float) -> str:
    return f"{sec:.2f} s ({sec / 60.0:.2f} min)"


def format_session_schedule(segments: list[dict], modes: dict[str, list[float]]) -> str:
    lines = ["Session schedule:"]

    warm_up_sec = 0.0
    rest_sec = 0.0
    transition_sec = 0.0
    mode_sec: dict[str, float] = {name: 0.0 for name in modes}
    task_count = 0
    in_task = False

    for segment in segments:
        duration = max(0.0, float(segment["end_s"]) - float(segment["start_s"]))
        btype = segment["block_type"]
        label = segment["sub_label"]

        if btype == "task":
            if not in_task:
                task_count += 1
                in_task = True
            if label.startswith("transition:"):
                transition_sec += duration
            elif label in mode_sec:
                mode_sec[label] += duration
        else:
            in_task = False
            if btype == "warm-up":
                warm_up_sec += duration
            elif btype == "rest":
                rest_sec += duration

        info = f"| next_task={segment['next_task_duration']:.0f} s" if segment.get("next_task_duration") is not None else ""
        lines.append(
            f"[{segment['start_s']:6.2f} .. {segment['end_s']:6.2f} s] | "
            f"{segment['block_type']:8s} | {segment['sub_label']:30s} | "
            f"{segment['f_start']:.3f} -> {segment['f_end']:.3f} Hz {info}"
        )

    lines.append("")
    lines.append("Summary:")
    lines.append("")
    lines.append(f"Total number of tasks: {task_count}")
    lines.append(f"Warm-up duration: {_format_sec_min(warm_up_sec)}")
    lines.append(f"Rest duration: {_format_sec_min(rest_sec)}")
    for mode_name, sec in mode_sec.items():
        lines.append(f"Breathing mode '{mode_name}' duration: {_format_sec_min(sec)}")
    lines.append(f"Transition duration: {_format_sec_min(transition_sec)}")
    return "\n".join(lines)


def _evaluate_segment_at(t_sec: float, segments: list[dict]) -> dict:
    """Returns the segment parameters for a given t_sec."""
    for segment in segments:
        if segment["start_s"] <= t_sec < segment["end_s"]:
            duration = segment["end_s"] - segment["start_s"]
            frac = 0.0 if duration <= 1e-9 else (t_sec - segment["start_s"]) / duration
            cur_hz = segment["f_start"] + (segment["f_end"] - segment["f_start"]) * frac
            return {
                "freq_hz": float(cur_hz),
                "block_type": segment["block_type"],
                "sub_label": segment["sub_label"],
                "remaining_sec": max(0.0, segment["end_s"] - t_sec),
                "next_task_duration": segment.get("next_task_duration"),
            }

    last = segments[-1]
    return {
        "freq_hz": float(last["f_end"]),
        "block_type": last["block_type"],
        "sub_label": last["sub_label"],
        "remaining_sec": 0.0,
        "next_task_duration": last.get("next_task_duration"),
    }


def run(
    session_number: str,
    filename_schedule: str,
    filename_rows: str,
    total_duration_sec: float = TOTAL_DURATION_SEC,
    x_history_sec: float = X_HISTORY_SEC,
    seed: int | None = None,
):
    segments = build_session_schedule(
        total_duration_sec=total_duration_sec,
        modes=MODES,
        task_duration_min_sec=TASK_DURATION_MIN_SEC,
        task_duration_max_sec=TASK_DURATION_MAX_SEC,
        rest_duration_min_sec=REST_DURATION_MIN_SEC,
        rest_duration_max_sec=REST_DURATION_MAX_SEC,
        rest_hz=REST_HZ,
        warm_up_duration_min_sec=WARM_UP_DURATION_MIN_SEC,
        warm_up_duration_max_sec=WARM_UP_DURATION_MAX_SEC,
        modes_per_task_min=MODES_PER_TASK_MIN,
        modes_per_task_max=MODES_PER_TASK_MAX,
        tr_duration_min_sec=TRANSITION_DURATION_MIN_SEC,
        tr_duration_max_sec=TRANSITION_DURATION_MAX_SEC,
        seed=seed,
    )

    session_schedule_txt = format_session_schedule(segments, MODES)
    save_txt_file(session_number, filename_schedule, session_schedule_txt)
    print(session_schedule_txt)

    t_start_pc_sec = time.time()
    prev_t_sec: float | None = None
    theta = 0.0
    prev_deriv: float | None = None

    rows: list[dict] = []

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.set_ylim(-1.3, 1.3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Warm-up -> task -> rest")

    ax.axhline(0.0, linestyle="--", linewidth=0.7, alpha=0.5, color="gray")
    ax.axhline(1.0, linestyle="--", linewidth=0.7, alpha=0.5, color="gray", label="Peak (+1)")
    ax.axhline(-1.0, linestyle="--", linewidth=0.7, alpha=0.5, color="gray", label="Trough (-1)")

    (wave_line,) = ax.plot([], [], linewidth=2, label="Sinusoid")
    (dot,) = ax.plot([], [], "o", markersize=10, label="Now")
    status_text = ax.text(
        0.02, 0.86, "", transform=ax.transAxes, fontsize=10, fontweight="bold"
    )
    ax.legend(loc="upper right")

    def update(_frame):
        nonlocal prev_t_sec, theta, prev_deriv

        now_pc_sec = time.time()
        now_ms = now_pc_sec * 1000.0
        t_sec = now_pc_sec - t_start_pc_sec

        if t_sec >= total_duration_sec:
            plt.close(fig)
            return wave_line, dot, status_text

        segment_info = _evaluate_segment_at(t_sec, segments)
        cur_hz = segment_info["freq_hz"]
        block_type = segment_info["block_type"]
        sub_label = segment_info["sub_label"]

        omega = 2.0 * np.pi * cur_hz
        if prev_t_sec is not None:
            dt = max(0.0, t_sec - prev_t_sec)
            if dt > 0:
                prev_hz = _evaluate_segment_at(prev_t_sec, segments)["freq_hz"]
                mean_hz = (prev_hz + cur_hz) * 0.5
                theta += 2.0 * np.pi * mean_hz * dt
        prev_t_sec = t_sec

        sine_val = float(np.sin(theta))
        deriv = float(omega * np.cos(theta))

        # peak is a change in the sign of the deriv from + to -
        peak_event = 0
        if prev_deriv is not None and prev_deriv > 0.0 and deriv <= 0.0 and sine_val > 0.0:
            peak_event = 1
        prev_deriv = deriv

        rows.append({
            "t_pc_ms": round(now_ms, 3),
            "t_rel_s": round(t_sec, 4),
            "sine_val": round(sine_val, 5),
            "derivative": round(deriv, 5),
            "freq_hz": round(cur_hz, 4),
            "block_type": block_type,
            "sub_label": sub_label,
            "peak_event": peak_event,
        })

        x_min = t_sec - x_history_sec * 0.5
        x_max = t_sec + x_history_sec * 0.5
        x_grid = np.linspace(x_min, x_max, 250)
        y_grid = np.sin(theta + omega * (x_grid - t_sec))

        ax.set_xlim(x_min, x_max)
        wave_line.set_data(x_grid, y_grid)
        dot.set_data([t_sec], [sine_val])

        if block_type == "rest":
            status_text.set_text(f"Rest {segment_info['remaining_sec']:.1f} s")
        elif block_type == "warm-up":
            next_duration = segment_info["next_task_duration"]
            duration_str = f"{next_duration:.0f} s" if next_duration is not None else "—"
            status_text.set_text(
                f"Warm-up | task in {segment_info['remaining_sec']:.1f} s | task duration: {duration_str} | {cur_hz:.2f} Hz"
            )
        else:
            status_text.set_text(f"Task [{sub_label}]: {cur_hz:.3f} Hz | {segment_info['remaining_sec']:.1f} s")

        return wave_line, dot, status_text

    _anim = FuncAnimation(fig, update, interval=16, blit=False, cache_frame_data=False)
    plt.tight_layout()
    plt.show()

    save_rows_csv(session_number, filename_rows, rows)
    print(f"{len(rows)} rows; {sum(r['peak_event'] for r in rows)} peaks")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Setup")
    parser.add_argument("--session_number", required=True, help="Session number (required)")
    return parser.parse_args()


def main():
    args = parse_args()
    session_number = args.session_number

    run(
        session_number=session_number,
        filename_schedule=f"breathing_schedule_{session_number}.txt",
        filename_rows=f"breathing_data_{session_number}.csv",
        total_duration_sec=TOTAL_DURATION_SEC,
        x_history_sec=X_HISTORY_SEC,
    )


if __name__ == "__main__":
    main()
