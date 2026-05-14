"""Closed-world browser sandbox unit checks."""

from urllib.parse import urlparse


def _normalize_allowed_url_origins(origins: list[str]) -> tuple[str, ...]:
    normalized = []
    for origin in origins:
        parsed = urlparse(origin)
        normalized.append(f"{parsed.scheme}://{parsed.netloc}".rstrip("/"))
    return tuple(normalized)


def _is_url_allowed(url: str, allowed_url_origins: tuple[str, ...]) -> bool:
    if url.startswith("about:") or url.startswith("data:"):
        return True
    if url.startswith("blob:"):
        return _is_url_allowed(url[5:], allowed_url_origins)

    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    return origin in allowed_url_origins


def _blocked_navigation_message(url: str) -> str:
    return f"Blocked navigation to external URL: {url}"


def test_browserenv_url_allowlist_rules():
    allowed_url_origins = _normalize_allowed_url_origins(["http://127.0.0.1:5000/"])

    assert allowed_url_origins == ("http://127.0.0.1:5000",)
    assert _is_url_allowed("http://127.0.0.1:5000/shopping/product/2", allowed_url_origins)
    assert _is_url_allowed("about:blank", allowed_url_origins)
    assert _is_url_allowed("data:text/html,<html></html>", allowed_url_origins)
    assert _is_url_allowed("blob:http://127.0.0.1:5000/12345", allowed_url_origins)

    assert not _is_url_allowed("https://www.amazon.com/", allowed_url_origins)
    assert not _is_url_allowed("https://google.com/search?q=earbuds", allowed_url_origins)
    assert not _is_url_allowed("chrome-error://chromewebdata/", allowed_url_origins)

    assert (
        _blocked_navigation_message("https://www.amazon.com/")
        == "Blocked navigation to external URL: https://www.amazon.com/"
    )
