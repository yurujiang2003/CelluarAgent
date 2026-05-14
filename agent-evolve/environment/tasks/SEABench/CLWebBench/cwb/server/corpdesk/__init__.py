"""CorpDesk site Blueprint."""

from flask import Blueprint

blueprint = Blueprint(
    "corpdesk",
    __name__,
    template_folder="templates",
    static_folder="static",
    static_url_path="static",
)

SITE_CONFIG = {
    "name": "corpdesk",
    "url_prefix": "/corpdesk",
    "blueprint": blueprint,
}

from cwb.server.corpdesk import routes  # noqa: F401, E402
