"""El servidor MCP del conector Documentos, montado en `/documentos/mcp`.

Cada pedido HTTP pasa por la sesión antes de llegar al protocolo MCP: sin un
Bearer que `sesion.credencial` acepte, la respuesta es 401 y ninguna
herramienta corre. El 401 dice dónde están los metadatos con que Claude inicia
sesión (`oauth`). El ID token que devuelve la sesión vale solo para ese pedido.
"""
from __future__ import annotations

import logging
import os

import anyio
import httpx
from fastapi import FastAPI
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.datastructures import Headers
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from modules.documentos import config, oauth, sesion
from modules.documentos.idp_google import Google
from modules.documentos.sellos import Sellos
from modules.documentos.docsapi import DocsApi

log = logging.getLogger(__name__)

# Dónde deja la envoltura el ID token del pedido, para que lo lea la herramienta.
_ID_TOKEN = "documentos.id_token"


def crear_servidor(docs_api_url: str, transport: httpx.AsyncBaseTransport | None = None
                   ) -> MCPServer:
    """El servidor MCP con sus dos herramientas. `transport` lo pasan los tests
    para reemplazar docs-api."""
    servidor = MCPServer("documentos")
    docs_api = DocsApi(docs_api_url, transport)

    @servidor.tool(description="Pide una URL de un solo uso para subir el zip de un "
                               "documento al portal Documentos.")
    async def crear_subida(slug: str, ctx: Context, base: str | None = None) -> dict:
        subida = await docs_api.crear_subida(_id_token_del_pedido(ctx), slug, base)
        return {k: subida[k] for k in ("url", "expires_at", "coleccion", "stem")}

    @servidor.tool(description="Informa si un documento existe en el portal Documentos, "
                               "su última versión y su URL.")
    async def consultar_documento(slug: str, base: str, ctx: Context) -> dict:
        documento = await docs_api.consultar(_id_token_del_pedido(ctx), base, slug)
        if documento is None:
            return {"existe": False, "coleccion": base, "stem": slug,
                    "ultima_version": None, "url": None}
        return {"existe": True, "coleccion": documento["coleccion"], "stem": documento["stem"],
                "ultima_version": documento["latest_version"], "url": documento["url"]}

    return servidor


def _id_token_del_pedido(ctx: Context) -> str:
    return ctx.request_context.request.scope[_ID_TOKEN]


class _ConSesion:
    """Envoltura ASGI que pide la sesión en cada pedido HTTP."""

    def __init__(self, app: ASGIApp, url_metadatos: str):
        self.app = app
        self.desafio = 'Bearer resource_metadata="%s"' % url_metadatos

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            id_token = await _id_token(Headers(scope=scope).get("authorization", ""))
            if id_token is None:
                await Response(status_code=401, headers={"WWW-Authenticate": self.desafio})(
                    scope, receive, send)
                return
            scope[_ID_TOKEN] = id_token
        await self.app(scope, receive, send)


async def _id_token(autorizacion: str) -> str | None:
    esquema, _, bearer = autorizacion.partition(" ")
    if esquema.lower() != "bearer" or not bearer:
        return None
    try:
        # A través del módulo: la sesión se reemplaza asignando `sesion.credencial`.
        # Fuera del event loop, porque la implementación real llama a Google.
        return await anyio.to_thread.run_sync(sesion.credencial, bearer)
    except sesion.SesionInvalida:
        return None


def montar(app: FastAPI, transport: httpx.AsyncBaseTransport | None = None
           ) -> MCPServer | None:
    """Monta el servidor en `/documentos` y lo devuelve: quien monta abre
    `servidor.session_manager.run()` en su `lifespan`. Sin una variable
    obligatoria no monta nada y devuelve None."""
    docs_api_url = os.environ.get("DOCS_API_URL")
    if not docs_api_url:
        _no_se_monta("DOCS_API_URL")
        return None
    try:
        ajustes = config.leer(os.environ)
    except config.FaltaVariable as falta:
        _no_se_monta(falta.nombre)
        return None
    sellador, idp = Sellos(ajustes.clave_sellado), Google(ajustes)
    sesion.configurar(ajustes, sellador, idp)
    oauth.registrar(app, ajustes, sellador, idp)
    servidor = crear_servidor(docs_api_url.rstrip("/"), transport)
    # El acceso lo controla la sesión, no el Host: un conector de claude.ai llega
    # con el nombre público del servidor, y el SDK sin configurar solo admite localhost.
    aplicacion = servidor.streamable_http_app(
        stateless_http=True, json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))
    app.mount("/documentos", _ConSesion(aplicacion, ajustes.url_metadatos_recurso))
    return servidor


def _no_se_monta(variable: str) -> None:
    log.error("%s no está definido en el entorno del contenedor mtia: "
              "el módulo Documentos (/documentos/mcp) no se monta", variable)
