"""Asset loading regression tests for the local shopping UI."""


def test_shopping_home_uses_only_local_assets(client):
    response = client.get("/shopping/")

    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "cdn.jsdelivr.net" not in html
    assert '/shopping/static/shopping.css' in html


def test_shopping_stylesheet_is_served_locally(client):
    response = client.get("/shopping/static/shopping.css")

    assert response.status_code == 200
    css = response.get_data(as_text=True)

    assert ".navbar" in css
    assert ".btn-danger" in css
