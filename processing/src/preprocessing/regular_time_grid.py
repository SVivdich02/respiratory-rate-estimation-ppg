from dataclasses import dataclass, field
from typing import Optional, Tuple, List

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage


@dataclass
class RegularTimeGridConfig:
    """Config is used to set preprocessing parameters.

    Attributes
    ----------
    columns : List[str]
       list of file columns for which we perform regular time grid (interpolation)
    t_ms_column : string
       the name of the file column that contains timestamps (in ms)
    grid_step_ms : int
       grid step in ms
    gap_ms : int
       the minimum length of an interval without measurements, which we consider to be a gap
    draw_plot : boolean
       the flag indicates whether to draw the plot at the end of processing
    plot_column : string
       the name of the file column for which we plot a graph with the original data and interpolated data
       this must be among the values of the 'columns' attribute
    plot_timestamp_start_ms : int
       to plot the result graph, we find the first gap that occurs after this timestamp (in ms)
    """

    columns: List[str] = field(default_factory=lambda: ["a_x", "a_y", "a_z", "g_x", "g_y", "g_z"])
    t_ms_column: str = "mpu_t_ms"
    grid_step_ms: int = 10
    gap_ms: int = 50
    draw_plot: bool = True
    plot_column: str = "a_z"
    plot_timestamp_start_sec: int = 0


class RegularTimeGrid:
    def __init__(self, config: Optional[RegularTimeGridConfig] = None):
        self.config = config or RegularTimeGridConfig()

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the regular time grid."""

        t_ms_raw = df[self.config.t_ms_column].to_numpy()
        print(f"{len(df)} rows, "
              f"{t_ms_raw[0]:.0f} … {t_ms_raw[-1]:.0f} ms "
              f"({(t_ms_raw[-1] - t_ms_raw[0]) / 60_000:.0f} min)")
        print(f"first five lines of the data:\n{df.head()}")

        grid, X, xp = self._resample_to_grid(df, t_ms_raw, self.config.columns)

        missing, run_length, gap_runs, in_gap = self._detect_gaps(grid, xp)
        print(
            f"{len(grid)} grid points; {missing.mean():.0%} had no row and were interpolated; "
            f"{np.sum(run_length > gap_runs)} gaps > {self.config.gap_ms} ms, "
            f"{in_gap.sum() * self.config.grid_step_ms / 1000:.1f} s in total"
        )

        if self.config.draw_plot:
            self._draw_plot(df, grid, X, t_ms_raw, in_gap)

        df_output = pd.DataFrame(X, columns=self.config.columns)
        df_output.insert(0, self.config.t_ms_column, grid)
        df_output["in_gap"] = in_gap
        return df_output


    def _resample_to_grid(
            self,
            df: pd.DataFrame,
            t_ms_raw: np.ndarray,
            columns: List[str],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate onto a regular {self.config.grid_step_ms} ms grid."""

        ms = np.round(t_ms_raw).astype(np.int64) # timestamps in whole milliseconds
        per_ms = df[columns].groupby(ms).mean()  # average the rows that share a millisecond

        grid = np.arange(ms[0], ms[-1] + 1, self.config.grid_step_ms)
        X = np.column_stack([np.interp(grid, per_ms.index, per_ms[column]) for column in columns])
        xp = per_ms.index.to_numpy()
        return grid, X, xp

    def _detect_gaps(
            self,
            grid: np.ndarray,
            xp: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        """Detect gaps between points longer than {self.config.gap_ms}."""

        gap_runs = self.config.gap_ms // self.config.grid_step_ms

        idx = np.searchsorted(xp, grid)
        left = np.where(idx > 0, np.abs(grid - xp[np.clip(idx - 1, 0, len(xp) - 1)]), np.inf)
        right = np.where(idx < len(xp), np.abs(xp[np.clip(idx, 0, len(xp) - 1)] - grid), np.inf)
        missing = np.minimum(left, right) > (self.config.grid_step_ms / 2)

        runs, n_runs = ndimage.label(missing)
        run_length = ndimage.sum(missing, runs, np.arange(1, n_runs + 1))

        in_gap = np.isin(runs, np.flatnonzero(run_length > gap_runs) + 1)
        return missing, run_length, gap_runs, in_gap

    def _draw_plot(
            self,
            df: pd.DataFrame,
            grid: np.ndarray,
            X: np.ndarray,
            t_ms_raw: np.ndarray,
            in_gap: np.ndarray,
    ) -> None:
        """Draw the first gap longer than {self.config.gap_ms} ms in the interval
        starting from the {self.config.plot_timestamp_start_sec} sec."""

        grid_sec = grid / 1000
        t_sec_raw = t_ms_raw / 1000
        gaps = np.flatnonzero(in_gap & (grid_sec > self.config.plot_timestamp_start_sec))

        if len(gaps) == 0:
            print(f"There are no gaps longer than {self.config.gap_ms} ms "
                  f"in the interval starting from the {self.config.plot_timestamp_start_sec} sec of measurements")

        window_start = gaps[0] if len(gaps) > 0 else self.config.plot_timestamp_start_sec
        view = slice(max(0, window_start - 100), min(len(grid_sec), window_start + 100))
        j = self.config.columns.index(self.config.plot_column)
        rows_in_view = (t_sec_raw >= grid_sec[view][0]) & (t_sec_raw <= grid_sec[view][-1])

        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.fill_between(
            grid_sec[view], 0, 1, where=in_gap[view], transform=ax.get_xaxis_transform(),
            color="blue", alpha=0.5, linewidth=0, label=f"gap > {self.config.gap_ms} ms: invalid"
        )
        ax.plot(
            t_sec_raw[rows_in_view], df.loc[rows_in_view, self.config.plot_column], "o",
            color="red", markersize=3, label="rows of the file"
        )
        ax.plot(grid_sec[view], X[view, j], linewidth=1, label=f"{self.config.grid_step_ms} ms grid")
        ax.set(xlabel="Time (s)", ylabel=f"{self.config.plot_column}",
               title=f"{self.config.plot_column} around a gap in the data stream")
        fig.legend(loc="outside lower center", ncol=3)
        plt.show()
