"""Flask application factory."""

from pathlib import Path

from flask import Flask


def create_app(data_dir: str | Path | None = None) -> Flask:
    """Create and configure the Flask application.

    Args:
        data_dir: Path to the seed data directory. Defaults to <project_root>/data/.
    """
    app = Flask(__name__)
    app.secret_key = "cwb-dev-key"

    if data_dir is None:
        data_dir = Path(__file__).resolve().parents[2] / "data"
    app.config["DATA_DIR"] = Path(data_dir)

    from cwb.server.shopping import SITE_CONFIG as shopping_cfg
    from cwb.server.corpdesk import SITE_CONFIG as corpdesk_cfg

    app.register_blueprint(
        shopping_cfg["blueprint"],
        url_prefix=shopping_cfg["url_prefix"],
    )
    app.register_blueprint(
        corpdesk_cfg["blueprint"],
        url_prefix=corpdesk_cfg["url_prefix"],
    )

    from cwb.server.api import api_bp

    app.register_blueprint(api_bp, url_prefix="/api")

    @app.route("/")
    def index():
        return (
            "<h3>CL-WebBench Sites</h3>"
            f'<ul><li><a href="{shopping_cfg["url_prefix"]}/">Shopping</a></li>'
            f'<li><a href="{corpdesk_cfg["url_prefix"]}/">CorpDesk</a></li></ul>'
        )

    return app
