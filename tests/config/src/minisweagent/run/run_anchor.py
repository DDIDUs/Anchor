#!/usr/bin/env python3
"""Run the AnchoredAgent with the specified task and configuration."""

from pathlib import Path
import typer
import yaml

from minisweagent import package_dir
from minisweagent.agents.anchor import AnchoredAgent
from minisweagent.environments import get_environment
from minisweagent.models import get_model

app = typer.Typer()


@app.command()
def main(
    task: str = typer.Option(..., "-t", "--task", help="Task/problem statement", show_default=False),
    model_name: str = typer.Option(None, "-m", "--model", help="Model name override"),
    config_path: Path = typer.Option(
        package_dir / "config" / "anchor.yaml",
        "-c",
        "--config",
        help="Path to the config file",
    ),
):
    """
    Run the AnchoredAgent on a given task.
    """
    if not config_path.exists():
        typer.echo(f"Config file not found: {config_path}", err=True)
        raise typer.Exit(code=1)

    config = yaml.safe_load(config_path.read_text())

    # Model configuration
    model_config = config.get("model", {})
    if model_name:
        model_config["model_name"] = model_name
    model = get_model(model_config)

    # Environment configuration
    env_config = config.get("environment", {})
    env = get_environment(env_config)

    agent = AnchoredAgent(
        model,
        env,
        **config.get("agent", {}),
    )

    agent.run(task)


if __name__ == "__main__":
    app()
