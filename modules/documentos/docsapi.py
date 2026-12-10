"""Cliente de docs-api, el backend del portal Documentos.

Cada llamada va con `Authorization: Bearer <ID token>`, el ID token de Google
que devolvió la sesión. Un error llega como `ToolError` con un texto que escribe
este módulo: de docs-api solo toma el `detail` de un 400.
"""
from __future__ import annotations

from urllib.parse import quote

import httpx
from mcp.server.mcpserver.exceptions import ToolError

TIMEOUT = 15.0

SIN_PERMISO = "El usuario no puede subir documentos al portal Documentos."
SIN_RESPUESTA = "El portal Documentos no respondió."


class DocsApi:
    def __init__(self, url: str, transport: httpx.AsyncBaseTransport | None = None):
        self.url = url
        self.transport = transport

    async def crear_subida(self, id_token: str, slug: str, base: str | None) -> dict:
        """`POST /docs/subidas`: la URL de subida de un solo uso y su vencimiento."""
        cuerpo = {"slug": slug} if base is None else {"slug": slug, "base": base}
        r = await self._pedir(id_token, "POST", "/docs/subidas", json=cuerpo)
        _exigir_exito(r)
        return r.json()

    async def consultar(self, id_token: str, base: str, slug: str) -> dict | None:
        """`GET /docs/{base}/{slug}`: el detalle del documento, o None si no existe."""
        r = await self._pedir(id_token, "GET",
                              "/docs/%s/%s" % (quote(base, safe=""), quote(slug, safe="")))
        if r.status_code == 404:
            return None
        _exigir_exito(r)
        return r.json()

    async def _pedir(self, id_token: str, metodo: str, ruta: str, **kwargs) -> httpx.Response:
        try:
            async with httpx.AsyncClient(
                    base_url=self.url, timeout=TIMEOUT, transport=self.transport,
                    headers={"Authorization": "Bearer " + id_token}) as cliente:
                r = await cliente.request(metodo, ruta, **kwargs)
        except httpx.HTTPError:
            raise ToolError(SIN_RESPUESTA) from None
        if r.status_code in (401, 403):
            raise ToolError(SIN_PERMISO)
        return r


def _exigir_exito(r: httpx.Response) -> None:
    if r.status_code == 200:
        return
    mensaje = "El portal Documentos rechazó el pedido (código %d)." % r.status_code
    if r.status_code == 400:
        mensaje += " " + _detalle(r)
    raise ToolError(mensaje)


def _detalle(r: httpx.Response) -> str:
    try:
        return str(r.json()["detail"])
    except (ValueError, KeyError, TypeError):
        return r.text
