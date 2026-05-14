"""CLI entry point: ``cwb-server`` command."""

import click


@click.command()
@click.option("--host", default="127.0.0.1", help="Bind address.")
@click.option("--port", default=5000, help="Port number.")
@click.option("--data-dir", default=None, help="Path to seed data directory.")
def serve(host: str, port: int, data_dir: str | None) -> None:
    """Start the CWB virtual website server."""
    from cwb.server.app import create_app

    app = create_app(data_dir=data_dir)
    app.run(host=host, port=port, debug=True)
