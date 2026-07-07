"""Command-line entry point for the rescue simulation."""

from __future__ import annotations

from .runtime import create_runtime


def main() -> None:
    """Run a short default simulation episode."""
    runtime = create_runtime(render=True)
    result = runtime.run(steps=250, agent_count=10)

    print("Simulation finished")
    print("Summary:")
    for key, value in result["summary"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()