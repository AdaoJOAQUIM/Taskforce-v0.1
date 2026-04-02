"""Taskforce CLI entry point."""

import typer
from rich.console import Console
from rich.panel import Panel

app = typer.Typer(name="taskforce", help="CPU-Optimized Multi-Agent AI Stack")
console = Console()


@app.command()
def start(
    agent: str = typer.Argument("godmod", help="Agent to start"),
    task: str = typer.Option("", "--task", "-t", help="Task description"),
    config: str = typer.Option("", "--config", "-c", help="Config file path"),
):
    """Start a Taskforce agent."""
    console.print(Panel(f"[bold green]Starting agent: {agent}[/bold green]"))
    import importlib
    mod = importlib.import_module(f"agents.{agent}.main")
    mod.main(task=task, config=config)


@app.command()
def status():
    """Show stack status."""
    import psutil
    console.print(f"CPU count: {psutil.cpu_count()}")
    console.print(f"RAM: {psutil.virtual_memory().total // 1024**3} GB")
    console.print(f"CPU freq: {psutil.cpu_freq().current:.0f} MHz")


@app.command()
def list_models():
    """List available CPU models."""
    from models.registry import ModelRegistry
    registry = ModelRegistry()
    for m in registry.list_models():
        console.print(f"  [cyan]{m.name}[/cyan] ({m.size_gb:.1f}GB) — {m.description}")


if __name__ == "__main__":
    app()
