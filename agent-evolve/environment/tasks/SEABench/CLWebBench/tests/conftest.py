"""Shared pytest fixtures."""

import os
from pathlib import Path

import pytest

from cwb.server.app import create_app
from cwb.server.api import internal_api_headers

os.environ.setdefault("AGENTLAB_EXP_ROOT", str(Path("/private/tmp") / "cwb_agentlab_results"))


class _InternalApiClient:
    def __init__(self, raw_client):
        self._raw_client = raw_client

    def _with_internal_headers(self, path: str, kwargs: dict) -> dict:
        if path.startswith("/api/"):
            headers = dict(kwargs.pop("headers", {}) or {})
            headers.update(internal_api_headers())
            kwargs["headers"] = headers
        return kwargs

    def get(self, path: str, **kwargs):
        return self._raw_client.get(path, **self._with_internal_headers(path, kwargs))

    def post(self, path: str, **kwargs):
        return self._raw_client.post(path, **self._with_internal_headers(path, kwargs))

    def __getattr__(self, name: str):
        return getattr(self._raw_client, name)


@pytest.fixture()
def app():
    app = create_app()
    app.config["TESTING"] = True
    yield app


@pytest.fixture()
def client(app):
    return _InternalApiClient(app.test_client())


@pytest.fixture()
def browser_client(app):
    return app.test_client()
