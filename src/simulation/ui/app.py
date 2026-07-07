"""Dash app for the live 3D simulation and comparison dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import DEFAULT_CONFIG
from dash import Dash, Input, Output, callback_context, dcc, html

from ..analysis.experiments import ExperimentResult
from ..core.simulation_app import SimulationApp
from ..runtime import (
    ALGORITHM_SPECS,
    AlgorithmRuntime,
    algorithm_label,
    build_actions,
    comparison_table,
    normalize_algorithm_name,
    run_all_algorithms,
    create_runtime,
)

Vector2 = Tuple[float, float]


def _grid_points(grid: Sequence[Sequence[int]], value: int) -> list[Vector2]:
    points: list[Vector2] = []
    for y, row in enumerate(grid):
        for x, cell in enumerate(row):
            if int(cell) == value:
                points.append((float(x), float(y)))
    return points


def _circle_points(
    center: Vector2,
    radius: float,
    z: float,
    segments: int = 48,
) -> tuple[list[float], list[float], list[float]]:
    angles = np.linspace(0.0, 2.0 * np.pi, segments)
    return (
        (center[0] + radius * np.cos(angles)).tolist(),
        (center[1] + radius * np.sin(angles)).tolist(),
        [z for _ in range(segments)],
    )


def _sensor_trace(center: Vector2, radius: float, z: float, color: str, name: str) -> go.Scatter3d:
    x, y, z_values = _circle_points(center, radius, z)
    return go.Scatter3d(
        x=x,
        y=y,
        z=z_values,
        mode="lines",
        line=dict(color=color, width=2),
        name=name,
        showlegend=False,
        hoverinfo="skip",
    )


def _add_floor_grid(fig: go.Figure, width: int, height: int, spacing: int = 8) -> None:
    for x in range(0, width + 1, spacing):
        fig.add_trace(
            go.Scatter3d(
                x=[x, x],
                y=[0, height],
                z=[0, 0],
                mode="lines",
                line=dict(color="rgba(120,120,120,0.18)", width=1),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    for y in range(0, height + 1, spacing):
        fig.add_trace(
            go.Scatter3d(
                x=[0, width],
                y=[y, y],
                z=[0, 0],
                mode="lines",
                line=dict(color="rgba(120,120,120,0.18)", width=1),
                showlegend=False,
                hoverinfo="skip",
            )
        )


def build_scene_figure(world, algorithm_name: str) -> go.Figure:
    state = world.environment.get_observation()
    height = world.environment.config.height
    width = world.environment.config.width

    fig = go.Figure()
    _add_floor_grid(fig, width=width, height=height)

    terrain = state["terrain"]
    for value, z_value, color, name, marker_size in [
        (3, 2.2, "rgba(220,220,220,0.9)", "Walls", 4),
        (2, 3.0, "rgba(180,180,180,0.85)", "Buildings", 6),
        (1, 1.2, "rgba(171,122,75,0.7)", "Rubble", 3),
        (4, 1.1, "rgba(255,120,60,0.95)", "Heat Source", 5),
        (5, 1.1, "rgba(70,220,120,0.95)", "Gas Source", 5),
        (6, 1.0, "rgba(255,80,130,0.95)", "Victim", 7),
        (7, 0.9, "rgba(80,180,255,0.95)", "Base Station", 8),
    ]:
        points = _grid_points(terrain, value)
        if points:
            x, y = zip(*points)
            fig.add_trace(
                go.Scatter3d(
                    x=list(x),
                    y=list(y),
                    z=[z_value] * len(points),
                    mode="markers",
                    marker=dict(size=marker_size, color=color, symbol="square"),
                    name=name,
                )
            )

    for index, agent in enumerate(world.agents):
        x, y = agent.position
        z = 0.6
        fig.add_trace(
            go.Scatter3d(
                x=[x],
                y=[y],
                z=[z],
                mode="markers+text",
                text=[f"A{index + 1}"],
                textposition="top center",
                marker=dict(size=8, color=DEFAULT_CONFIG.colors["cockroach"]),
                name=f"Cockroach {index + 1}",
            )
        )
        fig.add_trace(
            go.Cone(
                x=[x],
                y=[y],
                z=[z],
                u=[agent.velocity[0]],
                v=[agent.velocity[1]],
                w=[0.2],
                anchor="tail",
                sizemode="absolute",
                sizeref=1.2,
                colorscale=[[0, "#ffe66d"], [1, "#ffb703"]],
                showscale=False,
                name=f"Heading {index + 1}",
            )
        )
        fig.add_trace(
            _sensor_trace(
                (x, y),
                DEFAULT_CONFIG.sensor_ranges["thermal"] / 12.0,
                z,
                "rgba(255,140,90,0.55)",
                "Thermal Sensor",
            )
        )
        fig.add_trace(
            _sensor_trace(
                (x, y),
                DEFAULT_CONFIG.sensor_ranges["gas"] / 12.0,
                z,
                "rgba(90,255,140,0.55)",
                "Gas Sensor",
            )
        )

    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="#0c0f14",
        plot_bgcolor="#0c0f14",
        title=f"Live 3D Simulation - {algorithm_label(algorithm_name)}",
        scene=dict(
            xaxis=dict(title="X", backgroundcolor="#10151d", gridcolor="rgba(255,255,255,0.08)", showbackground=True),
            yaxis=dict(title="Y", backgroundcolor="#10151d", gridcolor="rgba(255,255,255,0.08)", showbackground=True),
            zaxis=dict(title="Z", backgroundcolor="#10151d", gridcolor="rgba(255,255,255,0.08)", showbackground=True),
            aspectmode="data",
        ),
    )
    return fig


def build_comparison_bar_figure(results: Dict[str, ExperimentResult]) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("Coverage", "Victims Found", "Battery", "Distance"),
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    metrics = [
        ("coverage", 1, 1, "#4FB0C6"),
        ("victims_found", 1, 2, "#E76F51"),
        ("battery", 2, 1, "#2A9D8F"),
        ("distance", 2, 2, "#F4A261"),
    ]

    labels = [result.algorithm for result in results.values()]
    for metric, row, col, color in metrics:
        fig.add_trace(
            go.Bar(
                x=labels,
                y=[float(result.summary.get(metric, 0.0)) for result in results.values()],
                marker_color=color,
                showlegend=False,
            ),
            row=row,
            col=col,
        )

    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=10, r=10, t=40, b=10),
        height=520,
        paper_bgcolor="#0c0f14",
        plot_bgcolor="#0c0f14",
        title="Algorithm Comparison Overview",
    )
    return fig


def build_timeseries_figure(results: Dict[str, ExperimentResult]) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("Coverage vs Time", "Victims vs Time", "Battery vs Time", "Distance vs Time"),
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    metrics = [
        ("coverage", 1, 1),
        ("victims_found", 1, 2),
        ("battery", 2, 1),
        ("distance", 2, 2),
    ]
    colors = {
        "boids": "#4FB0C6",
        "pso": "#F4A261",
        "aco": "#2A9D8F",
        "dqn": "#E76F51",
        "marl": "#9B5DE5",
    }

    for algorithm_name, result in results.items():
        x_values = list(range(len(result.metrics.coverage)))
        for metric, row, col in metrics:
            series = getattr(result.metrics, metric)
            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=series,
                    mode="lines",
                    name=result.algorithm,
                    line=dict(color=colors.get(algorithm_name, "#ffffff"), width=2),
                    showlegend=(row == 1 and col == 1),
                ),
                row=row,
                col=col,
            )

    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=10, r=10, t=40, b=10),
        height=560,
        paper_bgcolor="#0c0f14",
        plot_bgcolor="#0c0f14",
        title="All Algorithms on the Same Environment",
    )
    return fig


def _cards(world_summary: Dict[str, float], selected_algorithm: str) -> list[html.Div]:
    style = {
        "background": "linear-gradient(180deg, rgba(25,32,44,0.95), rgba(15,18,26,0.95))",
        "border": "1px solid rgba(255,255,255,0.08)",
        "borderRadius": "16px",
        "padding": "14px 16px",
        "color": "#e5edf7",
        "boxShadow": "0 8px 24px rgba(0,0,0,0.28)",
    }
    entries = [
        ("Selected", selected_algorithm),
        ("Coverage", f"{world_summary['coverage']:.1f}%"),
        ("Victims Found", f"{int(world_summary['victims_found'])}"),
        ("Battery", f"{world_summary['battery']:.1f}%"),
        ("Time", f"{world_summary['time']:.1f}s"),
        ("Distance", f"{world_summary['distance']:.1f}"),
    ]
    return [
        html.Div(
            [
                html.Div(label, style={"opacity": 0.7, "fontSize": "0.85rem"}),
                html.Div(value, style={"fontSize": "1.3rem", "fontWeight": 700}),
            ],
            style=style,
        )
        for label, value in entries
    ]


def _table(rows: list[dict[str, object]]) -> html.Table | html.Div:
    if not rows:
        return html.Div("No comparison data available.")

    headers = list(rows[0].keys())
    return html.Table(
        [
            html.Thead(
                html.Tr([html.Th(header, style={"textAlign": "left", "padding": "10px"}) for header in headers])
            ),
            html.Tbody(
                [
                    html.Tr(
                        [
                            html.Td(
                                row[header],
                                style={"padding": "10px", "borderTop": "1px solid rgba(255,255,255,0.08)"},
                            )
                            for header in headers
                        ]
                    )
                    for row in rows
                ]
            ),
        ],
        style={
            "width": "100%",
            "borderCollapse": "collapse",
            "background": "rgba(15,18,26,0.65)",
            "borderRadius": "12px",
            "overflow": "hidden",
        },
    )


@dataclass
class SimulationDashboardEngine:
    seed: int | None = None
    agent_count: int = 10
    steps: int = 250
    selected_algorithm: str = "boids"
    app: SimulationApp = field(default_factory=SimulationApp)
    runtime: AlgorithmRuntime = field(default_factory=create_runtime)
    comparison_results: Dict[str, ExperimentResult] = field(default_factory=dict)
    finished: bool = False

    def reset(
        self,
        *,
        algorithm: str | None = None,
        seed: int | None = None,
        agent_count: int | None = None,
        steps: int | None = None,
    ) -> None:
        if algorithm is not None:
            self.selected_algorithm = normalize_algorithm_name(algorithm)
        if seed is not None:
            self.seed = seed
        if agent_count is not None:
            self.agent_count = int(agent_count)
        if steps is not None:
            self.steps = int(steps)

        self.app = SimulationApp()
        self.app.reset(seed=self.seed, agent_count=self.agent_count)
        self.runtime = create_runtime()
        self.comparison_results = run_all_algorithms(
            seed=self.seed,
            agent_count=self.agent_count,
            steps=self.steps,
        )
        self.finished = False

    def advance(self) -> None:
        if self.finished:
            return
        actions = build_actions(self.app, self.selected_algorithm, self.runtime)
        _, _, done, _ = self.app.step(actions)
        self.finished = done

    def summary(self) -> Dict[str, float]:
        return self.app.world.summary()


def create_dashboard_app(
    *,
    seed: int | None = None,
    agent_count: int = 10,
    steps: int = 250,
    algorithm: str = "boids",
) -> Dash:
    engine = SimulationDashboardEngine(
        seed=seed,
        agent_count=agent_count,
        steps=steps,
        selected_algorithm=normalize_algorithm_name(algorithm),
    )
    engine.reset()

    app = Dash(__name__)
    app.title = "AI-Based Cyborg Cockroach Swarm"

    panel_style = {
        "background": "linear-gradient(180deg, rgba(17,22,31,0.98), rgba(10,14,20,0.98))",
        "padding": "18px",
        "borderRadius": "18px",
        "border": "1px solid rgba(255,255,255,0.08)",
        "boxShadow": "0 12px 28px rgba(0,0,0,0.35)",
        "color": "#edf2f7",
    }

    app.layout = html.Div(
        style={
            "minHeight": "100vh",
            "background": "radial-gradient(circle at top, #162033 0%, #0b0f16 42%, #07090d 100%)",
            "padding": "18px",
            "fontFamily": "Inter, Segoe UI, Arial, sans-serif",
            "color": "#edf2f7",
        },
        children=[
            html.Div(
                [
                    html.Div(
                        [
                            html.H1("AI-Based Cyborg Cockroach Swarm", style={"margin": 0, "fontSize": "2rem"}),
                            html.Div(
                                "User-selected algorithm, live 3D simulation, and comparison dashboard",
                                style={"opacity": 0.7},
                            ),
                        ]
                    ),
                    html.Div(id="status-line", style={"fontWeight": 600, "color": "#8ad4ff"}),
                ],
                style={
                    "display": "flex",
                    "justifyContent": "space-between",
                    "alignItems": "center",
                    "marginBottom": "16px",
                },
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Algorithm"),
                            dcc.Dropdown(
                                id="algorithm-dropdown",
                                options=[{"label": spec["label"], "value": name} for name, spec in ALGORITHM_SPECS.items()],
                                value=engine.selected_algorithm,
                                clearable=False,
                                style={"color": "#111"},
                            ),
                            html.Label("Seed", style={"marginTop": "12px", "display": "block"}),
                            dcc.Input(
                                id="seed-input",
                                type="number",
                                value=engine.seed,
                                debounce=True,
                                style={"width": "100%", "padding": "8px", "borderRadius": "10px"},
                            ),
                            html.Label("Agents", style={"marginTop": "12px", "display": "block"}),
                            dcc.Input(
                                id="agents-input",
                                type="number",
                                value=engine.agent_count,
                                debounce=True,
                                min=1,
                                max=10,
                                style={"width": "100%", "padding": "8px", "borderRadius": "10px"},
                            ),
                            html.Label("Steps", style={"marginTop": "12px", "display": "block"}),
                            dcc.Input(
                                id="steps-input",
                                type="number",
                                value=engine.steps,
                                debounce=True,
                                min=1,
                                style={"width": "100%", "padding": "8px", "borderRadius": "10px"},
                            ),
                            html.Button(
                                "Reset / Run",
                                id="reset-button",
                                n_clicks=0,
                                style={
                                    "marginTop": "14px",
                                    "width": "100%",
                                    "padding": "10px",
                                    "border": "none",
                                    "borderRadius": "12px",
                                    "background": "#4fb0c6",
                                    "color": "#0b0f16",
                                    "fontWeight": 700,
                                    "cursor": "pointer",
                                },
                            ),
                            html.Div(
                                [
                                    html.Div("Controls:", style={"marginTop": "16px", "opacity": 0.7}),
                                    html.Div(
                                        "Changing the algorithm resets the live world and recomputes the comparison set.",
                                        style={"fontSize": "0.9rem", "lineHeight": 1.5},
                                    ),
                                ],
                                style={"marginTop": "8px"},
                            ),
                        ],
                        style={"flex": "0 0 280px", **panel_style},
                    ),
                    html.Div(
                        [
                            dcc.Graph(
                                id="live-scene",
                                figure=build_scene_figure(engine.app.world, engine.selected_algorithm),
                                style={"height": "72vh"},
                            )
                        ],
                        style={"flex": "1 1 auto", "marginLeft": "16px", **panel_style},
                    ),
                    html.Div(
                        [
                            html.Div(
                                id="metric-cards",
                                children=_cards(engine.summary(), algorithm_label(engine.selected_algorithm)),
                                style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px"},
                            ),
                            dcc.Graph(
                                id="comparison-bar",
                                figure=build_comparison_bar_figure(engine.comparison_results),
                                style={"height": "42vh", "marginTop": "14px"},
                            ),
                        ],
                        style={"flex": "0 0 420px", "marginLeft": "16px", **panel_style},
                    ),
                ],
                style={"display": "flex", "gap": "16px", "alignItems": "stretch"},
            ),
            html.Div(
                [
                    dcc.Graph(
                        id="comparison-timeseries",
                        figure=build_timeseries_figure(engine.comparison_results),
                        style={"height": "55vh"},
                    ),
                    html.Div(
                        id="comparison-table",
                        children=_table(comparison_table(engine.comparison_results)),
                        style={"marginTop": "12px"},
                    ),
                ],
                style={"marginTop": "16px", **panel_style},
            ),
            dcc.Interval(id="tick", interval=500, n_intervals=0),
        ],
    )

    @app.callback(
        Output("live-scene", "figure"),
        Output("comparison-bar", "figure"),
        Output("comparison-timeseries", "figure"),
        Output("comparison-table", "children"),
        Output("metric-cards", "children"),
        Output("status-line", "children"),
        Input("tick", "n_intervals"),
        Input("reset-button", "n_clicks"),
        Input("algorithm-dropdown", "value"),
        Input("seed-input", "value"),
        Input("agents-input", "value"),
        Input("steps-input", "value"),
    )
    def _update_dashboard(_tick, _reset_clicks, algorithm_value, seed_value, agents_value, steps_value):
        triggered = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else ""
        algorithm_name = normalize_algorithm_name(algorithm_value)
        seed = None if seed_value in (None, "") else int(seed_value)
        agents = 10 if agents_value in (None, "") else int(agents_value)
        steps = 250 if steps_value in (None, "") else int(steps_value)

        if triggered in {"reset-button", "algorithm-dropdown", "seed-input", "agents-input", "steps-input"}:
            engine.reset(algorithm=algorithm_name, seed=seed, agent_count=agents, steps=steps)

        if triggered == "tick":
            engine.advance()

        status = "Running" if not engine.finished else "Completed"
        message = (
            f"{status} | Active: {algorithm_label(engine.selected_algorithm)} "
            f"| Seed: {engine.seed} | Agents: {engine.agent_count}"
        )

        return (
            build_scene_figure(engine.app.world, engine.selected_algorithm),
            build_comparison_bar_figure(engine.comparison_results),
            build_timeseries_figure(engine.comparison_results),
            _table(comparison_table(engine.comparison_results)),
            _cards(engine.summary(), algorithm_label(engine.selected_algorithm)),
            message,
        )

    return app


def launch_dashboard(
    *,
    seed: int | None = None,
    agent_count: int = 10,
    steps: int = 250,
    algorithm: str = "boids",
) -> None:
    app = create_dashboard_app(seed=seed, agent_count=agent_count, steps=steps, algorithm=algorithm)
    app.run(debug=False, host="127.0.0.1", port=8050)


__all__ = [
    "SimulationDashboardEngine",
    "build_comparison_bar_figure",
    "build_scene_figure",
    "build_timeseries_figure",
    "create_dashboard_app",
    "launch_dashboard",
]