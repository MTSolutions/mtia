"""El servidor MCP: las herramientas que lista, el 401 y el montaje en una app FastAPI."""
import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.documentos import montar

from .conftest import RUTA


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
    assert r.headers["www-authenticate"] == "Bearer"
    assert docs_api.pedidos == []


def test_bearer_que_la_sesion_rechaza_es_401(mcp, docs_api):
    mcp.iniciar()
    r, _ = mcp.llamar("crear_subida", {"slug": "x"}, bearer="bearer-que-la-sesion-rechaza")

    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert docs_api.pedidos == []


def test_otro_esquema_es_401(mcp, docs_api):
    r, _ = mcp.pedir("initialize", bearer=None,
                     cabeceras={"Authorization": "Basic dXN1YXJpbzpjbGF2ZQ=="})

    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert docs_api.pedidos == []


def test_responde_con_un_host_publico(mcp):
    r, m = mcp.pedir("initialize", {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "tests-documentos", "version": "1"}})

    assert r.status_code == 200, r.text
    assert "result" in m


def test_sin_docs_api_url_no_se_monta_y_lo_dice(monkeypatch, caplog):
    monkeypatch.delenv("DOCS_API_URL", raising=False)
    app = FastAPI()

    with caplog.at_level(logging.ERROR):
        assert montar(app) is None

    assert any(r.levelno == logging.ERROR and "DOCS_API_URL" in r.getMessage()
               for r in caplog.records)
    with TestClient(app) as http:
        assert http.post(RUTA, json={}).status_code == 404
