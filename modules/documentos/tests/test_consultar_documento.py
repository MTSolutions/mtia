"""`consultar_documento`: si un documento existe en el portal, su última versión y su URL."""
import json

import httpx
import pytest

from .conftest import BEARER, ID_TOKEN, objeto, texto

RUTA = "/docs/subidos/puesta-en-marcha"
URL_PORTAL = "https://portal.test/docs/subidos/puesta-en-marcha"
INGEST_TOKEN = "token-de-ingesta-de-docs-api"  # noqa: secreto -- de mentira

DETALLE = {
    "coleccion": "subidos", "stem": "puesta-en-marcha", "tipo": "documento",
    "titulo": "Puesta en marcha", "caption": None, "cliente": None, "linear_id": None,
    "latest_version": 3, "updated_at": "2026-12-10T12:00:00Z", "url": URL_PORTAL,
    "author": None, "versions": [],
}
NO_EXISTE = {"detail": "documento no encontrado"}


def _solo_get(respuesta):
    def manejador(pedido):
        if pedido.method != "GET":
            pytest.fail("consultar_documento hizo %s a docs-api" % pedido.method)
        return respuesta
    return manejador


def _consultar(mcp):
    mcp.iniciar()
    return mcp.llamar("consultar_documento", {"slug": "puesta-en-marcha", "base": "subidos"})


def test_documento_que_existe(mcp, docs_api):
    docs_api.responder("GET", RUTA, httpx.Response(200, json=DETALLE))

    _, resultado = _consultar(mcp)

    assert not resultado.get("isError")
    assert objeto(resultado) == {"existe": True, "coleccion": "subidos",
                                 "stem": "puesta-en-marcha", "ultima_version": 3,
                                 "url": URL_PORTAL}
    [pedido] = docs_api.pedidos
    assert pedido.headers["authorization"] == "Bearer " + ID_TOKEN


def test_documento_que_no_existe_no_es_error(mcp, docs_api):
    docs_api.responder("GET", RUTA, httpx.Response(404, json=NO_EXISTE))

    _, resultado = _consultar(mcp)

    assert not resultado.get("isError")
    assert objeto(resultado) == {"existe": False, "coleccion": "subidos",
                                 "stem": "puesta-en-marcha", "ultima_version": None,
                                 "url": None}


@pytest.mark.parametrize("respuesta", [
    httpx.Response(200, json=DETALLE), httpx.Response(404, json=NO_EXISTE)])
def test_solo_hace_get(mcp, docs_api, respuesta):
    manejador = _solo_get(respuesta)
    for metodo in ("GET", "POST", "PUT", "PATCH", "DELETE"):
        docs_api.responder(metodo, RUTA, manejador)
    docs_api.responder("POST", "/docs/subidas", manejador)

    _, resultado = _consultar(mcp)

    assert not resultado.get("isError")
    assert [p.method for p in docs_api.pedidos] == ["GET"]


def test_slug_y_base_van_codificados(mcp, docs_api):
    docs_api.responder("GET", "/docs/subidos/..%2Fx", httpx.Response(404, json=NO_EXISTE))
    mcp.iniciar()

    mcp.llamar("consultar_documento", {"slug": "../x", "base": "subidos"})

    [pedido] = docs_api.pedidos
    assert pedido.url.raw_path == b"/docs/subidos/..%2Fx"


def test_403_es_el_error_de_permisos(mcp, docs_api):
    docs_api.responder("GET", RUTA, httpx.Response(403, json={"detail": "sin permiso"}))

    _, resultado = _consultar(mcp)

    assert resultado["isError"] is True
    assert "no puede subir" in texto(resultado)


@pytest.mark.parametrize("respuesta", [
    httpx.Response(200, json=DETALLE), httpx.Response(404, json=NO_EXISTE)])
def test_ninguna_respuesta_trae_credenciales(mcp, docs_api, monkeypatch, respuesta):
    monkeypatch.setenv("DOCS_INGEST_TOKEN", INGEST_TOKEN)
    docs_api.responder("GET", RUTA, respuesta)
    mcp.iniciar()

    r, _ = mcp.llamar("consultar_documento", {"slug": "puesta-en-marcha", "base": "subidos"})

    completa = r.text + json.dumps(dict(r.headers))
    for secreto in (BEARER, ID_TOKEN, INGEST_TOKEN):
        assert secreto not in completa
