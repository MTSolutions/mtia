"""El 401 del MCP y los metadatos con que Claude descubre dónde iniciar sesión."""
import re

from .conftest import EMISOR, MCP_URL, ORIGEN


def _metadatos_del_recurso(mcp):
    r, _ = mcp.pedir("initialize", bearer=None)
    assert r.status_code == 401
    return re.fullmatch(r'Bearer resource_metadata="([^"]+)"',
                        r.headers["www-authenticate"]).group(1)


def test_el_401_dice_donde_estan_los_metadatos(mcp):
    url = _metadatos_del_recurso(mcp)
    r = mcp.http.get(url)

    assert url == ORIGEN + "/.well-known/oauth-protected-resource/documentos/mcp"
    assert r.status_code == 200
    assert r.json()["resource"] == MCP_URL
    assert r.json()["authorization_servers"][0] == EMISOR


def test_metadatos_del_authorization_server(mcp):
    r = mcp.http.get(ORIGEN + "/.well-known/oauth-authorization-server/documentos")

    assert r.status_code == 200
    meta = r.json()
    assert meta["issuer"] == EMISOR
    assert meta["authorization_endpoint"] == EMISOR + "/authorize"
    assert meta["token_endpoint"] == EMISOR + "/token"
    assert meta["response_types_supported"] == ["code"]
    assert meta["grant_types_supported"] == ["authorization_code", "refresh_token"]
    assert meta["code_challenge_methods_supported"] == ["S256"]
    assert "offline_access" in meta["scopes_supported"]
    assert meta["client_id_metadata_document_supported"] is True
    assert meta["token_endpoint_auth_methods_supported"] == ["none"]


def test_los_metadatos_no_piden_bearer(mcp):
    for url in (_metadatos_del_recurso(mcp),
                ORIGEN + "/.well-known/oauth-authorization-server/documentos"):
        r = mcp.http.get(url, headers={"Authorization": "Bearer cualquier-cosa"})
        assert r.status_code == 200
        assert mcp.http.get(url).status_code == 200
