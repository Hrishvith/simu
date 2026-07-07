"""Batch experiment utilities for comparing algorithms."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping

from .graphs import Graphs
from .metrics import MetricTracker


@dataclass
class ExperimentResult:
	algorithm: str
	summary: Dict[str, float]
	metrics: MetricTracker


@dataclass
class ExperimentRunner:
	output_dir: Path = Path("graphs")
	graphs: Graphs = field(default_factory=Graphs)

	def __post_init__(self) -> None:
		self.graphs = Graphs(output_dir=self.output_dir)

	def compare(self, results: Mapping[str, ExperimentResult]) -> Path:
		comparison = {name: result.summary for name, result in results.items()}
		return self.graphs.compare_algorithms(comparison)

	def export_time_series(self, result: ExperimentResult) -> Dict[str, Path]:
		time_points = list(range(len(result.metrics.coverage)))
		return self.graphs.plot_all(
			time_points,
			result.metrics.coverage,
			result.metrics.victims_found,
			result.metrics.battery,
			result.metrics.distance,
			algorithm_name=result.algorithm,
		)


__all__ = ["ExperimentResult", "ExperimentRunner"]
