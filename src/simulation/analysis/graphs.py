"""Plot generation utilities for simulation results.

This module creates publication-style Matplotlib figures for:
- Coverage vs Time
- Victims vs Time
- Battery vs Time
- Distance vs Time
- Bar chart comparing all algorithms

Each plotting function saves a PNG automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class Graphs:
    """Generate and save simulation graphs as PNG files."""

    output_dir: Path = field(default_factory=lambda: Path("graphs"))
    dpi: int = 180
    style: str = "seaborn-v0_8-darkgrid"

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_coverage_vs_time(
        self,
        time_points: Sequence[float],
        coverage_values: Sequence[float],
        algorithm_name: str = "Simulation",
        filename: Optional[str] = None,
    ) -> Path:
        return self._line_plot(
            time_points=time_points,
            series_values=coverage_values,
            ylabel="Coverage",
            title=f"Coverage vs Time - {algorithm_name}",
            filename=filename or f"{self._slug(algorithm_name)}_coverage_vs_time.png",
            color="#4FB0C6",
            y_formatter=self._percent_formatter,
        )

    def plot_victims_vs_time(
        self,
        time_points: Sequence[float],
        victims_values: Sequence[float],
        algorithm_name: str = "Simulation",
        filename: Optional[str] = None,
    ) -> Path:
        return self._line_plot(
            time_points=time_points,
            series_values=victims_values,
            ylabel="Victims Found",
            title=f"Victims vs Time - {algorithm_name}",
            filename=filename or f"{self._slug(algorithm_name)}_victims_vs_time.png",
            color="#E76F51",
            y_formatter=None,
        )

    def plot_battery_vs_time(
        self,
        time_points: Sequence[float],
        battery_values: Sequence[float],
        algorithm_name: str = "Simulation",
        filename: Optional[str] = None,
    ) -> Path:
        return self._line_plot(
            time_points=time_points,
            series_values=battery_values,
            ylabel="Battery",
            title=f"Battery vs Time - {algorithm_name}",
            filename=filename or f"{self._slug(algorithm_name)}_battery_vs_time.png",
            color="#2A9D8F",
            y_formatter=self._percent_formatter,
        )

    def plot_distance_vs_time(
        self,
        time_points: Sequence[float],
        distance_values: Sequence[float],
        algorithm_name: str = "Simulation",
        filename: Optional[str] = None,
    ) -> Path:
        return self._line_plot(
            time_points=time_points,
            series_values=distance_values,
            ylabel="Distance Travelled",
            title=f"Distance vs Time - {algorithm_name}",
            filename=filename or f"{self._slug(algorithm_name)}_distance_vs_time.png",
            color="#F4A261",
            y_formatter=None,
        )

    def compare_algorithms(
        self,
        algorithm_metrics: Mapping[str, Mapping[str, float]],
        filename: Optional[str] = None,
    ) -> Path:
        """Create a bar chart comparing all algorithms.

        Expected metrics per algorithm may include:
        - coverage
        - victims_found
        - battery
        - distance
        """

        algorithms = list(algorithm_metrics.keys())
        if not algorithms:
            raise ValueError("algorithm_metrics must contain at least one algorithm")

        coverage = [float(algorithm_metrics[name].get("coverage", 0.0)) for name in algorithms]
        victims = [float(algorithm_metrics[name].get("victims_found", 0.0)) for name in algorithms]
        battery = [float(algorithm_metrics[name].get("battery", 0.0)) for name in algorithms]
        distance = [float(algorithm_metrics[name].get("distance", 0.0)) for name in algorithms]

        with plt.style.context(self.style):
            fig, ax = plt.subplots(figsize=(11, 6))
            x = list(range(len(algorithms)))
            width = 0.2

            ax.bar([index - 1.5 * width for index in x], coverage, width, label="Coverage", color="#4FB0C6")
            ax.bar([index - 0.5 * width for index in x], victims, width, label="Victims Found", color="#E76F51")
            ax.bar([index + 0.5 * width for index in x], battery, width, label="Battery", color="#2A9D8F")
            ax.bar([index + 1.5 * width for index in x], distance, width, label="Distance", color="#F4A261")

            ax.set_title("Algorithm Comparison")
            ax.set_xlabel("Algorithm")
            ax.set_ylabel("Normalized / Raw Metrics")
            ax.set_xticks(x)
            ax.set_xticklabels(algorithms, rotation=15, ha="right")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.legend(frameon=True)
            fig.tight_layout()

            output = self._resolve_filename(filename or "algorithm_comparison.png")
            fig.savefig(output, dpi=self.dpi, bbox_inches="tight")
            plt.close(fig)
            return output

    def plot_all(
        self,
        time_points: Sequence[float],
        coverage_values: Sequence[float],
        victims_values: Sequence[float],
        battery_values: Sequence[float],
        distance_values: Sequence[float],
        algorithm_name: str = "Simulation",
        comparison_metrics: Optional[Mapping[str, Mapping[str, float]]] = None,
    ) -> Dict[str, Path]:
        """Generate all requested plots and return their saved paths."""

        saved = {
            "coverage": self.plot_coverage_vs_time(time_points, coverage_values, algorithm_name),
            "victims": self.plot_victims_vs_time(time_points, victims_values, algorithm_name),
            "battery": self.plot_battery_vs_time(time_points, battery_values, algorithm_name),
            "distance": self.plot_distance_vs_time(time_points, distance_values, algorithm_name),
        }
        if comparison_metrics is not None:
            saved["comparison"] = self.compare_algorithms(comparison_metrics)
        return saved

    def _line_plot(
        self,
        *,
        time_points: Sequence[float],
        series_values: Sequence[float],
        ylabel: str,
        title: str,
        filename: str,
        color: str,
        y_formatter=None,
    ) -> Path:
        if len(time_points) != len(series_values):
            raise ValueError("time_points and series_values must have the same length")

        with plt.style.context(self.style):
            fig, ax = plt.subplots(figsize=(10, 5.5))
            ax.plot(time_points, series_values, color=color, linewidth=2.5)
            ax.fill_between(time_points, series_values, alpha=0.12, color=color)
            ax.set_title(title)
            ax.set_xlabel("Time")
            ax.set_ylabel(ylabel)
            ax.grid(True, linestyle="--", alpha=0.35)
            if y_formatter is not None:
                ax.yaxis.set_major_formatter(y_formatter)
            fig.tight_layout()

            output = self._resolve_filename(filename)
            fig.savefig(output, dpi=self.dpi, bbox_inches="tight")
            plt.close(fig)
            return output

    def _resolve_filename(self, filename: str) -> Path:
        output = self.output_dir / filename
        output.parent.mkdir(parents=True, exist_ok=True)
        return output

    @staticmethod
    def _percent_formatter(value, _position=None):
        return f"{value:.0f}%"

    @staticmethod
    def _slug(value: str) -> str:
        return "".join(character.lower() if character.isalnum() else "_" for character in value).strip("_") or "simulation"


__all__ = ["Graphs"]