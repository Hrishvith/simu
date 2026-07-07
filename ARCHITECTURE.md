# AI-Based Cyborg Cockroach Swarm for Search and Rescue

## Goal

A shared simulation environment that can run five swarm-control approaches against the same world state, physics, targets, and metrics.

## Project Layout

```text
simulation/
  ARCHITECTURE.md
  src/
    simulation/
      __init__.py
      main.py
      config/
        __init__.py
        settings.py
      core/
        __init__.py
        types.py
        interfaces.py
        simulation_app.py
      environment/
        __init__.py
        world.py
        dynamics.py
        rewards.py
        observations.py
        events.py
      agents/
        __init__.py
        cockroach.py
        survivor.py
        obstacle.py
        base_agent.py
      algorithms/
        __init__.py
        boids/
          __init__.py
          boids_controller.py
        pso/
          __init__.py
          pso_controller.py
        aco/
          __init__.py
          aco_controller.py
        dqn/
          __init__.py
          dqn_controller.py
          network.py
          replay_buffer.py
        marl/
          __init__.py
          marl_controller.py
          policy.py
      rendering/
        __init__.py
        pygame_renderer.py
        hud.py
        camera.py
      analysis/
        __init__.py
        metrics.py
        experiments.py
        plots.py
  tests/
    test_environment/
    test_algorithms/
    test_rendering/
```

## File Responsibilities

### `src/simulation/main.py`

Application entry point that wires configuration, environment creation, algorithm selection, rendering, and experiment execution.

### `src/simulation/config/settings.py`

Central configuration for map size, swarm size, obstacle density, rescue target count, reward weights, and algorithm-specific hyperparameters.

### `src/simulation/core/types.py`

Shared data structures used across the project, such as vectors, observations, actions, metrics, and experiment result records.

### `src/simulation/core/interfaces.py`

Abstract contracts for environments, agents, and swarm algorithms so every algorithm can interact with the same simulation API.

### `src/simulation/core/simulation_app.py`

Orchestrates episodes, resets, stepping, logging, and algorithm swapping without changing the environment contract.

### `src/simulation/environment/world.py`

Owns the simulation world state: terrain, rescues, cockroaches, obstacles, pheromone fields, and update sequencing.

### `src/simulation/environment/dynamics.py`

Shared motion and collision rules applied consistently regardless of which algorithm is active.

### `src/simulation/environment/rewards.py`

Reward shaping and termination logic used by learning-based algorithms while remaining available to heuristic algorithms for scoring.

### `src/simulation/environment/observations.py`

Builds the observation tensors and feature vectors consumed by DQN and MARL, while also exposing the same state summary to heuristic controllers.

### `src/simulation/environment/events.py`

Event definitions for rescue discovery, obstacle contact, swarm fragmentation, and episode completion.

### `src/simulation/agents/base_agent.py`

Base agent abstraction shared by cockroaches, survivors, and other world entities.

### `src/simulation/agents/cockroach.py`

Cyborg cockroach agent model, including sensors, state, and actuation hooks.

### `src/simulation/agents/survivor.py`

Search-and-rescue target model with visibility and rescue state.

### `src/simulation/agents/obstacle.py`

Static or dynamic obstacle representation.

### `src/simulation/algorithms/boids/boids_controller.py`

Reynolds Boids swarm controller that maps world observations to cohesion, alignment, and separation drives.

### `src/simulation/algorithms/pso/pso_controller.py`

Particle Swarm Optimization controller that maintains particle memory and global best state.

### `src/simulation/algorithms/aco/aco_controller.py`

Ant Colony Optimization controller that manages pheromone-driven exploration and exploitation.

### `src/simulation/algorithms/dqn/dqn_controller.py`

Deep Q Network controller that selects discrete actions from shared observations.

### `src/simulation/algorithms/dqn/network.py`

Neural network definition for Q-value approximation.

### `src/simulation/algorithms/dqn/replay_buffer.py`

Experience replay store for DQN training.

### `src/simulation/algorithms/marl/marl_controller.py`

Multi-agent reinforcement learning controller that coordinates multiple cockroach policies.

### `src/simulation/algorithms/marl/policy.py`

Policy abstraction or shared network wrapper for MARL agents.

### `src/simulation/rendering/pygame_renderer.py`

Pygame visualization of the world, swarm, survivors, obstacles, and debug overlays.

### `src/simulation/rendering/hud.py`

Heads-up display for episode status, metrics, and algorithm name.

### `src/simulation/rendering/camera.py`

Camera and viewport logic for large map rendering.

### `src/simulation/analysis/metrics.py`

Common experiment metrics such as rescue rate, time-to-rescue, collision count, coverage, and path efficiency.

### `src/simulation/analysis/experiments.py`

Batch experiment runner for comparing all five algorithms under identical seeds and scenarios.

### `src/simulation/analysis/plots.py`

Matplotlib plotting layer for result comparison and publication-ready figures.

## Shared Environment Contract

All five algorithms must call the same environment interface:

- `reset()` to initialize the world
- `step(actions)` to advance the simulation
- `get_observation(agent_id)` or equivalent shared observation API
- `get_reward()` for learning algorithms
- `is_done()` for episode termination
- `render()` handled separately by the Pygame layer

## Import Direction

The dependency flow should stay one-way:

- `main.py` imports `config`, `core`, `environment`, `algorithms`, `rendering`, and `analysis`
- `simulation_app.py` imports `interfaces`, `world`, `metrics`, and the selected controller
- `environment/*` imports only `core/types.py`, `agents/*`, and local helpers
- `algorithms/*` imports `core/interfaces.py`, `core/types.py`, and `environment/observations.py`
- `rendering/*` imports `core/types.py` and `environment/world.py`
- `analysis/*` imports `core/types.py`, `core/interfaces.py`, and result records

## Design Rule

Heuristic and learning algorithms must not own separate worlds. They only differ in the controller layer; the environment, agents, rewards, and metrics remain shared.
