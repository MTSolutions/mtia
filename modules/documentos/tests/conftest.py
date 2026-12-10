"""La costura de los tests del módulo Documentos.

Los tests hablan MCP por HTTP (JSON-RPC sobre `POST /documentos/mcp`) con una
app FastAPI que monta el módulo, como lo hace Claude. Se reemplazan los dos
bordes: la sesión (`sesion.credencial`) y docs-api (`httpx.MockTransport`).
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.documentos import montar, sellos, sesion

ORIGEN = "https://conector.verificacion.test"
RUTA = "/documentos/mcp"
MCP_URL = ORIGEN + RUTA
DOCS_API_URL = "http://docs-api.test"
GOOGLE_CLIENT_ID = "cliente-de-pruebas.apps.googleusercontent.com"
GOOGLE_SECRETO = "secreto-de-google-de-pruebas"  # noqa: secreto -- de mentira
CLAVE_SELLADO = "clave-de-sellado-de-pruebas"  # noqa: secreto -- de mentira
BEARER = "bearer-de-claude"
ID_TOKEN = "id-token-de-google"  # noqa: secreto -- de mentira, lo entrega el doble de la sesión


class DocsApi:
    """El doble de docs-api: anota cada pedido y responde lo que el test le programó."""

    def __init__(self):
        self.pedidos: list[httpx.Request] = []
        self.respuestas: dict[tuple[str, str], object] = {}

    def responder(self, metodo, ruta, respuesta):
        """`respuesta` es un `httpx.Response` o una función que recibe el pedido."""
        self.respuestas[(metodo, ruta)] = respuesta

    def __call__(self, pedido: httpx.Request) -> httpx.Response:
        self.pedidos.append(pedido)
        clave = (pedido.method, pedido.url.raw_path.decode())
        if clave not in self.respuestas:
            pytest.fail("docs-api recibió un pedido que el test no programó: %s %s" % clave)
        respuesta = self.respuestas[clave]
        return respuesta(pedido) if callable(respuesta) else respuesta


class ClienteMcp:
    """JSON-RPC sobre `POST /documentos/mcp`. Lee la respuesta como JSON o como SSE."""

    def __init__(self, http: TestClient):
        self.http = http
        self.n = 0

    def pedir(self, metodo, params=None, bearer=BEARER, cabeceras=None, notificacion=False):
        """Devuelve la respuesta HTTP y el mensaje JSON-RPC que responde al pedido."""
        mensaje = {"jsonrpc": "2.0", "method": metodo}
        if params is not None:
            mensaje["params"] = params
        if not notificacion:
            self.n += 1
            mensaje["id"] = self.n
        todas = {"Accept": "application/json, text/event-stream"}
        if bearer:
            todas["Authorization"] = "Bearer " + bearer
        todas.update(cabeceras or {})
        r = self.http.post(RUTA, json=mensaje, headers=todas)
        return r, _mensaje(r, mensaje.get("id"))

    def iniciar(self, bearer=BEARER):
        r, m = self.pedir("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "tests-documentos", "version": "1"}}, bearer=bearer)
        assert r.status_code == 200, r.text
        self.pedir("notifications/initialized", bearer=bearer, notificacion=True)
        return m["result"]

    def llamar(self, herramienta, argumentos, bearer=BEARER):
        """`tools/call`: la respuesta HTTP y el resultado de la herramienta."""
        r, m = self.pedir("tools/call", {"name": herramienta, "arguments": argumentos},
                          bearer=bearer)
        return r, (m or {}).get("result")


def _mensaje(r, ident):
    textos = [r.text]
    if "text/event-stream" in r.headers.get("content-type", ""):
        textos = [l[5:].strip() for l in r.text.splitlines() if l.startswith("data:")]
    for texto in textos:
        try:
            dato = json.loads(texto)
        except ValueError:
            continue
        if isinstance(dato, dict) and dato.get("id") == ident:
            return dato
    return None


def objeto(resultado):
    """El objeto JSON que devolvió la herramienta: `structuredContent` o el texto
    JSON del primer bloque de `content`."""
    if isinstance(resultado.get("structuredContent"), dict):
        return resultado["structuredContent"]
    return json.loads(resultado["content"][0]["text"])


def texto(resultado):
    """El texto del primer bloque de `content`: el mensaje de un error."""
    return resultado["content"][0]["text"]


def _credencial(bearer):
    if bearer != BEARER:
        raise sesion.SesionInvalida("Bearer desconocido para el test")
    return ID_TOKEN


class Reloj:
    """Reemplaza `sellos.ahora`: la hora real del comienzo del test, más lo que se avanzó.
    Parte en un segundo entero, para que un vencimiento caiga justo en `avanzar`."""

    def __init__(self):
        self.hora = float(int(time.time()))

    def __call__(self):
        return self.hora

    def avanzar(self, segundos):
        self.hora += segundos


@pytest.fixture
def reloj(monkeypatch):
    reloj = Reloj()
    monkeypatch.setattr(sellos, "ahora", reloj)
    return reloj


@pytest.fixture
def docs_api():
    return DocsApi()


@pytest.fixture
def entorno(monkeypatch):
    """Las variables obligatorias del módulo."""
    for nombre, valor in {"DOCS_API_URL": DOCS_API_URL, "DOCUMENTOS_MCP_URL": MCP_URL,
                          "DOCS_GOOGLE_CLIENT_ID": GOOGLE_CLIENT_ID,
                          "DOCS_GOOGLE_CLIENT_SECRET": GOOGLE_SECRETO,
                          "DOCUMENTOS_CLAVE_SELLADO": CLAVE_SELLADO}.items():
        monkeypatch.setenv(nombre, valor)


@pytest.fixture
def app(entorno, monkeypatch, docs_api):
    """Una app nueva por test: `session_manager.run()` se abre una sola vez por servidor."""
    monkeypatch.setattr(sesion, "credencial", _credencial)
    servidor = None

    @asynccontextmanager
    async def lifespan(_app):
        async with servidor.session_manager.run():
            yield

    app = FastAPI(lifespan=lifespan)
    servidor = montar(app, transport=httpx.MockTransport(docs_api))
    return app


@pytest.fixture
def mcp(app):
    with TestClient(app, base_url=ORIGEN) as http:
        yield ClienteMcp(http)
