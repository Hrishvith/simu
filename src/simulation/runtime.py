"""Runtime orchestration helpers for the dashboard and simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Tuple, Optional

from .analysis.experiments import ExperimentResult
from .analysis.metrics import MetricTracker
from .core.simulation_app import SimulationApp

Vector2 = Tuple[float, float]
ActionMap = Dict[str, Vector2]


# ------------------------------------------------------------------
# Supported algorithms
# ------------------------------------------------------------------

ALGORITHM_SPECS = {
    "boids": {
        "label": "Boids",
        "description": "Flocking-based search",
    },
    "pso": {
        "label": "PSO",
        "description": "Particle Swarm Optimization",
    },
    "aco": {
        "label": "ACO",
        "description": "Ant Colony Optimization",
    },
    "dqn": {
        "label": "DQN",
        "description": "Deep Q Network",
    },
    "marl": {
        "label": "MARL",
        "description": "Multi-Agent Reinforcement Learning",
    },
}


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------

def normalize_algorithm_name(name: str | None) -> str:
    """Normalize an algorithm identifier."""

    if not name:
        return "boids"

    name = name.lower().strip()

    if name not in ALGORITHM_SPECS:
        return "boids"

    return name


def algorithm_label(name: str) -> str:
    """Return display label."""

    name = normalize_algorithm_name(name)
    return ALGORITHM_SPECS[name]["label"]


# ------------------------------------------------------------------
# Runtime
# ------------------------------------------------------------------

@dataclass
class AlgorithmRuntime:
    """
    Stores runtime state for dashboard algorithms.
    """

    algorithm: str = "boids"

    def reset(self, algorithm: str = "boids") -> None:
        self.algorithm = normalize_algorithm_name(algorithm)

    @property
    def label(self) -> str:
        return algorithm_label(self.algorithm)
# ------------------------------------------------------------------
# Runtime factory
# ------------------------------------------------------------------

def create_runtime(algorithm: str = "boids") -> AlgorithmRuntime:
    """
    Create an algorithm runtime.
    """
    runtime = AlgorithmRuntime()
    runtime.reset(algorithm)
    return runtime


# ------------------------------------------------------------------
# Action generation
# ------------------------------------------------------------------

def _constant_velocity(dx: float, dy: float) -> Vector2:
    return float(dx), float(dy)


def build_actions(
    app: SimulationApp,
    algorithm: str,
    runtime: AlgorithmRuntime,
) -> ActionMap:
    """
    Generate simple movement actions for every cockroach.

    These are placeholder controllers that allow the dashboard
    to animate correctly. Real algorithms can later replace
    these rules.
    """

    algorithm = normalize_algorithm_name(algorithm)

    actions: ActionMap = {}

    for index, agent in enumerate(app.world.agents):

        if algorithm == "boids":

            direction = (
                1.0 if index % 2 == 0 else -1.0,
                0.6 if index % 3 == 0 else -0.6,
            )

        elif algorithm == "pso":

            direction = (
                0.9,
                0.3,
            )

        elif algorithm == "aco":

            direction = (
                0.4,
                0.9,
            )

        elif algorithm == "dqn":

            direction = (
                -0.6,
                0.7,
            )

        elif algorithm == "marl":

            direction = (
                0.7,
                -0.5,
            )

        else:

            direction = (
                0.0,
                0.0,
            )

        actions[getattr(agent, "identifier", f"A{index+1}")] = _constant_velocity(
            direction[0],
            direction[1],
        )

    return actions


# ------------------------------------------------------------------
# Single experiment
# ------------------------------------------------------------------

def _run_single_algorithm(
    algorithm: str,
    *,
    seed: int | None,
    agent_count: int,
    steps: int,
) -> ExperimentResult:

    app = SimulationApp()

    app.reset(
        seed=seed,
        agent_count=agent_count,
    )

    runtime = create_runtime(algorithm)

    for _ in range(steps):

        actions = build_actions(
            app,
            algorithm,
            runtime,
        )

        _, _, done, _ = app.step(actions)

        if done:
            break

    tracker = app.metrics

    return ExperimentResult(
        algorithm=algorithm_label(algorithm),
        summary=tracker.summary(),
        metrics=tracker,
    )
# ------------------------------------------------------------------
# Run all algorithms
# ------------------------------------------------------------------

def run_all_algorithms(
    *,
    seed: int | None = None,
    agent_count: int = 10,
    steps: int = 250,
) -> Dict[str, ExperimentResult]:
    """
    Execute all supported algorithms on the same environment.
    """

    results: Dict[str, ExperimentResult] = {}

    for algorithm in ALGORITHM_SPECS:

        results[algorithm] = _run_single_algorithm(
            algorithm,
            seed=seed,
            agent_count=agent_count,
            steps=steps,
        )

    return results


# ------------------------------------------------------------------
# Comparison table
# ------------------------------------------------------------------

def comparison_table(
    results: Dict[str, ExperimentResult],
) -> list[dict[str, object]]:
    """
    Convert experiment results into a table suitable for Dash.
    """

    rows: list[dict[str, object]] = []

    for algorithm, result in results.items():

        summary = result.summary

        rows.append(
            {
                "Algorithm": result.algorithm,
                "Coverage (%)": round(float(summary.get("coverage", 0.0)), 2),
                "Victims": int(summary.get("victims_found", 0)),
                "Battery (%)": round(float(summary.get("battery", 0.0)), 2),
                "Distance": round(float(summary.get("distance", 0.0)), 2),
                "Messages": int(summary.get("messages", 0)),
            }
        )

    rows.sort(
        key=lambda row: row["Coverage (%)"],
        reverse=True,
    )

    return rows


# ------------------------------------------------------------------
# Dashboard helper
# ------------------------------------------------------------------

def available_algorithms() -> list[str]:
    """
    Return all supported algorithm names.
    """

    return list(ALGORITHM_SPECS.keys())