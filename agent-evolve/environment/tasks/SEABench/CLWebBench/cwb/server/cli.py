"""CLI entry point: ``cwb-server`` command."""

import click


@click.command()
@click.option("--host", default="127.0.0.1", help="Bind address.")
@click.option("--port", default=5000, help="Port number.")
@click.option("--data-dir", default=None, help="Path to seed data directory.")
@click.option("--debug/--no-debug", default=False, help="Run Flask in debug/reloader mode.")
def serve(host: str, port: int, data_dir: str | None, debug: bool) -> None:
    """Start the CWB virtual website server."""
    from cwb.server.app import create_app

    app = create_app(data_dir=data_dir)
    app.run(host=host, port=port, debug=debug, use_reloader=debug)


if __name__ == "__main__":
    serve()
