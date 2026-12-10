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

import html
from urllib.parse import urlencode, urlsplit

from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from modules.documentos.config import Config
from modules.documentos.idp_google import Google
from modules.documentos.sellos import PEDIDO, SelloInvalido, Sellos

VIDA_PEDIDO = 600  # cubre el consentimiento y el paso por el proveedor de identidad

# Lo que `/authorize` guarda del pedido de Claude, sellado, mientras dura el login.
_CAMPOS_DEL_PEDIDO = ("client_id", "redirect_uri", "code_challenge", "state", "resource")

_CONSENTIMIENTO = """<!doctype html>
<html lang="es">
<head><meta charset="utf-8"><title>Documentos: autorizar a Claude</title></head>
<body>
<h1>Claude pide acceso al portal Documentos</h1>
<p>Claude ({host}) quiere publicar en el portal Documentos a tu nombre.</p>
<form method="post" action="{action}">
<input type="hidden" name="pedido" value="{pedido}">
<button type="submit" name="decision" value="aceptar">Aceptar</button>
<button type="submit" name="decision" value="rechazar">Rechazar</button>
</form>
</body>
</html>
"""


def registrar(app: FastAPI, config: Config, sellos: Sellos, idp: Google) -> None:
    """Agrega los endpoints a `app`. Va antes de montar `/documentos`, que atrapa
    todo pedido bajo esa ruta y le pide Bearer."""
    servidor = _Servidor(config, sellos, idp)
    emisor = config.emisor
    for url, endpoint, metodos in [
            (config.url_metadatos_recurso, servidor.metadatos_recurso, ["GET"]),
            (config.url_metadatos_servidor, servidor.metadatos_servidor, ["GET"]),
            (emisor + "/authorize", servidor.pedir_consentimiento, ["GET"]),
            (emisor + "/authorize", servidor.decidir, ["POST"])]:
        app.add_route(urlsplit(url).path, endpoint, methods=metodos)


class _Servidor:
    def __init__(self, config: Config, sellos: Sellos, idp: Google):
        self.config = config
        self.sellos = sellos
        self.idp = idp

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

    async def pedir_consentimiento(self, request: Request) -> Response:
        """`GET /authorize`: un pedido inválido es un 400 sin redirección, para que
        ningún error salga hacia un URI que no está registrado."""
        q = request.query_params
        error = self._validar(q)
        if error:
            return _error(400, *error)
        pedido = self.sellos.sellar(PEDIDO, {k: q[k] for k in _CAMPOS_DEL_PEDIDO},
                                    vida=VIDA_PEDIDO)
        pagina = _CONSENTIMIENTO.format(
            host=html.escape(urlsplit(q["redirect_uri"]).netloc),
            action=html.escape(self.config.emisor + "/authorize"), pedido=html.escape(pedido))
        # La pantalla no se puede incrustar: el clic en «Aceptar» es del usuario.
        return HTMLResponse(pagina, headers={
            "Cache-Control": "no-store", "X-Frame-Options": "DENY",
            "Content-Security-Policy": "frame-ancestors 'none'"})

    def _validar(self, q) -> tuple[str, str] | None:
        """El primer parámetro que falla, en el orden de la spec: (error, descripción)."""
        if q.get("client_id") != self.config.claude_client_id:
            return "invalid_request", "client_id desconocido"
        if q.get("redirect_uri") != self.config.claude_redirect_uri:
            return "invalid_request", "redirect_uri no registrado"
        if q.get("response_type") != "code":
            return "unsupported_response_type", "solo se acepta response_type=code"
        if not q.get("code_challenge"):
            return "invalid_request", "falta code_challenge"
        if q.get("code_challenge_method") != "S256":
            return "invalid_request", "solo se acepta code_challenge_method=S256"
        if not q.get("state"):
            return "invalid_request", "falta state"
        if q.get("resource") != self.config.mcp_url:
            return "invalid_target", "resource no es este servidor MCP"
        return None

    async def decidir(self, request: Request) -> Response:
        """`POST /authorize`, la respuesta del usuario. Al aceptar, el pedido sellado
        viaja al proveedor de identidad como `state`: su plazo cubre ese paso."""
        form = await request.form()
        try:
            pedido = self.sellos.abrir(PEDIDO, form.get("pedido"))
        except SelloInvalido:
            return _error(400, "invalid_request", "el pedido no es válido o venció")
        if form.get("decision") == "aceptar":
            return RedirectResponse(self.idp.url_de_login(form["pedido"]), status_code=302)
        return _a_claude(pedido, error="access_denied")


def _a_claude(pedido: dict, **params) -> RedirectResponse:
    """302 al `redirect_uri` de Claude con `params` y su `state`."""
    uri = pedido["redirect_uri"]
    separador = "&" if "?" in uri else "?"
    return RedirectResponse(uri + separador + urlencode(dict(params, state=pedido["state"])),
                            status_code=302)


def _error(codigo: int, error: str, descripcion: str) -> JSONResponse:
    return JSONResponse({"error": error, "error_description": descripcion},
                        status_code=codigo, headers={"Cache-Control": "no-store"})
