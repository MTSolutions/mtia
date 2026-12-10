"""El servidor MCP: las herramientas que lista, el 401 y el montaje en una app FastAPI."""
import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.documentos import config, montar

from .conftest import (CLAVE_SELLADO, GOOGLE_CLIENT_ID, GOOGLE_SECRETO, MCP_URL, RUTA,
                       WWW_AUTHENTICATE)


def test_lista_exactamente_las_dos_herramientas(mcp):
    mcp.iniciar()
    _, m = mcp.pedir("tools/list")
    herramientas = {h["name"]: h for h in m["result"]["tools"]}

    assert set(herramientas) == {"crear_subida", "consultar_documento"}
    assert herramientas["crear_subida"]["inputSchema"]["required"] == ["slug"]
    assert set(herramientas["crear_subida"]["inputSchema"]["properties"]) == {"slug", "base"}
    assert herramientas["consultar_documento"]["inputSchema"]["required"] == ["slug", "base"]
    for h in herramientas.values():
        assert h["description"].strip() and "\n" not in h["description"]


@pytest.mark.parametrize("metodo, params", [
    ("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                    "clientInfo": {"name": "tests-documentos", "version": "1"}}),
    ("tools/list", None),
    ("tools/call", {"name": "crear_subida", "arguments": {"slug": "x"}}),
])
def test_sin_bearer_es_401(mcp, docs_api, metodo, params):
    r, _ = mcp.pedir(metodo, params, bearer=None)

    assert r.status_code == 401
    assert r.headers["www-authenticate"] == WWW_AUTHENTICATE
    assert docs_api.pedidos == []


def test_bearer_que_la_sesion_rechaza_es_401(mcp, docs_api):
    mcp.iniciar()
    r, _ = mcp.llamar("crear_subida", {"slug": "x"}, bearer="bearer-que-la-sesion-rechaza")

    assert r.status_code == 401
    assert r.headers["www-authenticate"] == WWW_AUTHENTICATE
    assert docs_api.pedidos == []


def test_otro_esquema_es_401(mcp, docs_api):
    r, _ = mcp.pedir("initialize", bearer=None,
                     cabeceras={"Authorization": "Basic dXN1YXJpbzpjbGF2ZQ=="})

    assert r.status_code == 401
    assert r.headers["www-authenticate"] == WWW_AUTHENTICATE
    assert docs_api.pedidos == []


def test_responde_con_un_host_publico(mcp):
    r, m = mcp.pedir("initialize", {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "tests-documentos", "version": "1"}})

    assert r.status_code == 200, r.text
    assert "result" in m


@pytest.mark.parametrize("valor", [None, ""])
@pytest.mark.parametrize("variable", [
    "DOCS_API_URL", "DOCUMENTOS_MCP_URL", "DOCS_GOOGLE_CLIENT_ID", "DOCS_GOOGLE_CLIENT_SECRET",
    "DOCUMENTOS_CLAVE_SELLADO"])
def test_sin_una_variable_obligatoria_no_se_monta_y_la_nombra(entorno, monkeypatch, caplog,
                                                               variable, valor):
    if valor is None:
        monkeypatch.delenv(variable)
    else:
        monkeypatch.setenv(variable, valor)
    app = FastAPI()

    with caplog.at_level(logging.DEBUG):
        assert montar(app) is None

    assert any(r.levelno == logging.ERROR and variable in r.getMessage()
               for r in caplog.records)
    for secreto in (GOOGLE_SECRETO, CLAVE_SELLADO):
        assert secreto not in caplog.text
    with TestClient(app) as http:
        assert http.post(RUTA, json={}).status_code == 404


def test_una_clave_de_sellado_corta_no_monta_el_modulo(entorno, monkeypatch, caplog):
    corta = "ñ" * 15 + "x"  # 16 caracteres, 31 bytes en UTF-8
    monkeypatch.setenv("DOCUMENTOS_CLAVE_SELLADO", corta)
    app = FastAPI()

    with caplog.at_level(logging.DEBUG):
        assert montar(app) is None

    [error] = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert "DOCUMENTOS_CLAVE_SELLADO" in error and "32 bytes" in error
    assert corta not in caplog.text
    with TestClient(app) as http:
        assert http.post(RUTA, json={}).status_code == 404
    monkeypatch.setenv("DOCUMENTOS_CLAVE_SELLADO", corta + "x")
    assert montar(FastAPI()) is not None


def test_sin_las_variables_de_google_valen_sus_endpoints():
    obligatorias = {"DOCUMENTOS_MCP_URL": MCP_URL, "DOCS_GOOGLE_CLIENT_ID": GOOGLE_CLIENT_ID,
                    "DOCS_GOOGLE_CLIENT_SECRET": GOOGLE_SECRETO,
                    "DOCUMENTOS_CLAVE_SELLADO": CLAVE_SELLADO}

    por_omision = config.leer(obligatorias)
    definidos = config.leer(dict(obligatorias,
                                 DOCUMENTOS_GOOGLE_AUTH_URL="http://google.test/auth",
                                 DOCUMENTOS_GOOGLE_TOKEN_URL="http://google.test/token",
                                 DOCUMENTOS_GOOGLE_JWKS_URL="http://google.test/certs"))

    assert (por_omision.google_auth_url, por_omision.google_token_url,
            por_omision.google_jwks_url) == (
        "https://accounts.google.com/o/oauth2/v2/auth", "https://oauth2.googleapis.com/token",
        "https://www.googleapis.com/oauth2/v3/certs")
    assert (definidos.google_auth_url, definidos.google_token_url,
            definidos.google_jwks_url) == (
        "http://google.test/auth", "http://google.test/token", "http://google.test/certs")
