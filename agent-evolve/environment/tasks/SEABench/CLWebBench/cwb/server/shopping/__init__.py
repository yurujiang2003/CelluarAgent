"""Shopping site Blueprint."""

from flask import Blueprint

blueprint = Blueprint(
    "shopping",
    __name__,
    template_folder="templates",
    static_folder="static",
    static_url_path="static",
)

SITE_CONFIG = {
    "name": "shopping",
    "url_prefix": "/shopping",
    "blueprint": blueprint,
}

from cwb.server.shopping import routes  # noqa: F401, E402
