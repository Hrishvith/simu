"""Convenience wrappers around the graph generation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

from .graphs import Graphs


def plot_coverage_vs_time(time_points: Sequence[float], coverage_values: Sequence[float], algorithm_name: str = "Simulation", output_dir: Path | str = Path("graphs")) -> Path:
	return Graphs(output_dir=Path(output_dir)).plot_coverage_vs_time(time_points, coverage_values, algorithm_name)


def plot_victims_vs_time(time_points: Sequence[float], victims_values: Sequence[float], algorithm_name: str = "Simulation", output_dir: Path | str = Path("graphs")) -> Path:
	return Graphs(output_dir=Path(output_dir)).plot_victims_vs_time(time_points, victims_values, algorithm_name)


def plot_battery_vs_time(time_points: Sequence[float], battery_values: Sequence[float], algorithm_name: str = "Simulation", output_dir: Path | str = Path("graphs")) -> Path:
	return Graphs(output_dir=Path(output_dir)).plot_battery_vs_time(time_points, battery_values, algorithm_name)


def plot_distance_vs_time(time_points: Sequence[float], distance_values: Sequence[float], algorithm_name: str = "Simulation", output_dir: Path | str = Path("graphs")) -> Path:
	return Graphs(output_dir=Path(output_dir)).plot_distance_vs_time(time_points, distance_values, algorithm_name)


def compare_algorithms(algorithm_metrics: Mapping[str, Mapping[str, float]], output_dir: Path | str = Path("graphs")) -> Path:
	return Graphs(output_dir=Path(output_dir)).compare_algorithms(algorithm_metrics)


__all__ = [
	"compare_algorithms",
	"plot_battery_vs_time",
	"plot_coverage_vs_time",
	"plot_distance_vs_time",
	"plot_victims_vs_time",
]
