"""El authorization server OAuth 2.1 del conector: metadatos, `/authorize` y `/token`.

El servidor MCP es su propio authorization server y emite sus propios tokens. El
login del usuario lo hace el proveedor de identidad (`idp_google`); este módulo
no sabe cuál es.

Endpoints Starlette simples en vez de `mcp.server.auth`: el SDK no anuncia
`client_id_metadata_document_supported` ni el método `none`, sirve los metadatos
fuera de la ruta que RFC 8414 fija para un emisor con ruta, y responde algunos
errores de `/authorize` con una redirección donde aquí van con un 400.
"""
from __future__ import annotations

from urllib.parse import urlsplit

from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import JSONResponse

from modules.documentos.config import Config


def registrar(app: FastAPI, config: Config) -> None:
    """Agrega los endpoints a `app`. Va antes de montar `/documentos`, que atrapa
    todo pedido bajo esa ruta y le pide Bearer."""
    servidor = _Servidor(config)
    for url, endpoint, metodos in [
            (config.url_metadatos_recurso, servidor.metadatos_recurso, ["GET"]),
            (config.url_metadatos_servidor, servidor.metadatos_servidor, ["GET"])]:
        app.add_route(urlsplit(url).path, endpoint, methods=metodos)


class _Servidor:
    def __init__(self, config: Config):
        self.config = config

    async def metadatos_recurso(self, _request: Request) -> JSONResponse:
        """RFC 9728."""
        return JSONResponse({"resource": self.config.mcp_url,
                             "authorization_servers": [self.config.emisor]})

    async def metadatos_servidor(self, _request: Request) -> JSONResponse:
        """RFC 8414. Claude se identifica con su documento de metadatos de cliente
        (CIMD) solo si se anuncian las dos últimas claves; sin ellas cae al
        registro dinámico de clientes, que este servidor no tiene."""
        emisor = self.config.emisor
        return JSONResponse({
            "issuer": emisor,
            "authorization_endpoint": emisor + "/authorize",
            "token_endpoint": emisor + "/token",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "scopes_supported": ["offline_access"],
            "client_id_metadata_document_supported": True,
            "token_endpoint_auth_methods_supported": ["none"],
        })
