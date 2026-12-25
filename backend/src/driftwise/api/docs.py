"""Interactive API docs (Swagger UI and ReDoc) with pinned, integrity-checked assets.

FastAPI's built-in pages load ``swagger-ui-dist@5`` and ``redoc@2`` from jsDelivr by *major*
version and without Subresource Integrity, so the page could change (or be tampered with) under
us. Here every asset is pinned to an exact version and carries its SHA-384 ``integrity`` hash:
a browser refuses to run a file that does not match. To upgrade, change a version and its hash
together (hashes are computed from the files of the npm package, which jsDelivr serves
unmodified — see ``backend/README.md``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from html import escape

from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_oauth2_redirect_html
from fastapi.responses import HTMLResponse

SWAGGER_UI_VERSION = "5.36.0"
REDOC_VERSION = "2.5.4"
_CDN = "https://cdn.jsdelivr.net/npm"


@dataclass(frozen=True)
class Asset:
    url: str
    integrity: str  # "sha384-<base64>"

    def attrs(self, attribute: str) -> str:
        return (
            f'{attribute}="{escape(self.url)}" integrity="{self.integrity}" '
            'crossorigin="anonymous" referrerpolicy="no-referrer"'
        )


SWAGGER_JS = Asset(
    f"{_CDN}/swagger-ui-dist@{SWAGGER_UI_VERSION}/swagger-ui-bundle.js",
    "sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+",
)
SWAGGER_CSS = Asset(
    f"{_CDN}/swagger-ui-dist@{SWAGGER_UI_VERSION}/swagger-ui.css",
    "sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc",
)
REDOC_JS = Asset(
    f"{_CDN}/redoc@{REDOC_VERSION}/bundles/redoc.standalone.js",
    "sha384-w447zOpYfw/1Tv/5AK9NfHTlQIqE3RVR6KY62jCyy9zNDgO64cMwGGP1Fj0zJVf5",
)
ASSETS = (SWAGGER_JS, SWAGGER_CSS, REDOC_JS)

SWAGGER_PARAMETERS = {
    "dom_id": "#swagger-ui",
    "layout": "BaseLayout",
    "deepLinking": True,
    "showExtensions": True,
    "showCommonExtensions": True,
    "persistAuthorization": False,
}


def swagger_ui_html(*, openapi_url: str, title: str, oauth2_redirect_url: str) -> str:
    settings = json.dumps({**SWAGGER_PARAMETERS, "url": openapi_url}, indent=2)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{escape(title)}</title>
<link rel="stylesheet" type="text/css" {SWAGGER_CSS.attrs("href")}>
</head>
<body>
<div id="swagger-ui"></div>
<script {SWAGGER_JS.attrs("src")}></script>
<script>
const settings = {settings};
settings.oauth2RedirectUrl = window.location.origin + {json.dumps(oauth2_redirect_url)};
settings.presets = [SwaggerUIBundle.presets.apis, SwaggerUIBundle.SwaggerUIStandalonePreset];
window.ui = SwaggerUIBundle(settings);
</script>
</body>
</html>
"""


def redoc_html(*, openapi_url: str, title: str) -> str:
    # No web fonts: Google Fonts CSS cannot carry an integrity hash; ReDoc uses system fonts.
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>body {{ margin: 0; padding: 0; }}</style>
</head>
<body>
<noscript>ReDoc requires JavaScript to show the documentation.</noscript>
<redoc spec-url="{escape(openapi_url)}"></redoc>
<script {REDOC_JS.attrs("src")}></script>
</body>
</html>
"""


def install_docs(
    app: FastAPI,
    *,
    openapi_url: str,
    title: str,
    docs_url: str = "/api/docs",
    redoc_url: str = "/api/redoc",
    oauth2_redirect_url: str = "/docs/oauth2-redirect",
) -> None:
    """Serve the pinned Swagger UI, its OAuth2 redirect helper and ReDoc (not in the schema)."""
    swagger = swagger_ui_html(
        openapi_url=openapi_url,
        title=f"{title} - Swagger UI",
        oauth2_redirect_url=oauth2_redirect_url,
    )
    redoc = redoc_html(openapi_url=openapi_url, title=f"{title} - ReDoc")

    @app.get(docs_url, include_in_schema=False)
    def swagger_ui() -> HTMLResponse:
        return HTMLResponse(swagger)

    @app.get(oauth2_redirect_url, include_in_schema=False)
    def swagger_ui_redirect() -> HTMLResponse:
        return get_swagger_ui_oauth2_redirect_html()

    @app.get(redoc_url, include_in_schema=False)
    def redoc_page() -> HTMLResponse:
        return HTMLResponse(redoc)
