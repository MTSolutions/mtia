"""`crear_subida`: pide a docs-api la URL de subida con el ID token del usuario."""
import json

import httpx
import pytest

from .conftest import BEARER, ID_TOKEN, objeto, texto

URL_SUBIDA = "https://portal.test/docs-api/docs/subidas/token-de-subida"
VENCE = "2026-12-10T17:15:00Z"
INGEST_TOKEN = "token-de-ingesta-de-docs-api"  # noqa: secreto -- de mentira


def _emitida(pedido):
    cuerpo = json.loads(pedido.content)
    return httpx.Response(200, json={
        "url": URL_SUBIDA, "expires_at": VENCE,
        "coleccion": cuerpo.get("base", "subidos"), "stem": cuerpo["slug"]})


def test_pide_la_url_con_el_id_token_y_la_devuelve(mcp, docs_api):
    docs_api.responder("POST", "/docs/subidas", _emitida)
    mcp.iniciar()

    r, resultado = mcp.llamar("crear_subida", {"slug": "puesta-en-marcha", "base": "cmpc"})

    assert r.status_code == 200
    [pedido] = docs_api.pedidos
    assert (pedido.method, pedido.url.path) == ("POST", "/docs/subidas")
    assert json.loads(pedido.content) == {"slug": "puesta-en-marcha", "base": "cmpc"}
    assert pedido.headers["authorization"] == "Bearer " + ID_TOKEN
    assert not resultado.get("isError")
    assert objeto(resultado) == {"url": URL_SUBIDA, "expires_at": VENCE,
                                 "coleccion": "cmpc", "stem": "puesta-en-marcha"}


def test_sin_base_no_la_manda(mcp, docs_api):
    docs_api.responder("POST", "/docs/subidas", _emitida)
    mcp.iniciar()

    mcp.llamar("crear_subida", {"slug": "puesta-en-marcha"})

    [pedido] = docs_api.pedidos
    assert json.loads(pedido.content) == {"slug": "puesta-en-marcha"}


@pytest.mark.parametrize("codigo", [401, 403])
def test_403_dice_que_el_usuario_no_puede_subir(mcp, docs_api, codigo):
    docs_api.responder("POST", "/docs/subidas",
                       httpx.Response(codigo, json={"detail": "sin permiso de escritura"}))
    mcp.iniciar()

    r, resultado = mcp.llamar("crear_subida", {"slug": "puesta-en-marcha"})

    assert resultado["isError"] is True
    assert "no puede subir" in texto(resultado)
    assert "http" not in r.text


def test_400_lleva_el_detalle_de_docs_api(mcp, docs_api):
    docs_api.responder("POST", "/docs/subidas",
                       httpx.Response(400, json={"detail": "slug inválido: 'A B'"}))
    mcp.iniciar()

    _, resultado = mcp.llamar("crear_subida", {"slug": "A B"})

    assert resultado["isError"] is True
    assert "slug inválido: 'A B'" in texto(resultado)


def test_docs_api_no_responde_es_un_error_sin_url(mcp, docs_api):
    def sin_red(pedido):
        raise httpx.ConnectError("sin red", request=pedido)

    docs_api.responder("POST", "/docs/subidas", sin_red)
    mcp.iniciar()

    r, resultado = mcp.llamar("crear_subida", {"slug": "puesta-en-marcha"})

    assert resultado["isError"] is True
    assert "no respondió" in texto(resultado)
    assert "http" not in r.text


def test_ninguna_respuesta_trae_credenciales(mcp, docs_api, monkeypatch):
    monkeypatch.setenv("DOCS_INGEST_TOKEN", INGEST_TOKEN)
    mcp.iniciar()
    respuestas = []

    docs_api.responder("POST", "/docs/subidas", _emitida)
    respuestas.append(mcp.llamar("crear_subida", {"slug": "puesta-en-marcha"})[0])
    docs_api.responder("POST", "/docs/subidas", httpx.Response(403, json={"detail": "no"}))
    respuestas.append(mcp.llamar("crear_subida", {"slug": "puesta-en-marcha"})[0])
    respuestas.append(mcp.llamar("crear_subida", {"slug": "puesta-en-marcha"},
                                 bearer="bearer-que-la-sesion-rechaza")[0])

    assert [r.status_code for r in respuestas] == [200, 200, 401]
    for r in respuestas:
        completa = r.text + json.dumps(dict(r.headers))
        for secreto in (BEARER, ID_TOKEN, INGEST_TOKEN):
            assert secreto not in completa
