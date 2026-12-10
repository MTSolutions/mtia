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

import base64
import hashlib
import hmac
import html
import secrets
import threading
from urllib.parse import urlencode, urlsplit

import anyio
from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from modules.documentos import sellos, sesion
from modules.documentos.config import Config
from modules.documentos.idp_google import Google, IdpNoResponde, IdpRechazo

VIDA_PEDIDO = 600  # la del pedido en el consentimiento, del `state` y de la cookie de login
VIDA_CODIGO = 60
VIDA_REFRESH = 30 * 24 * 3600  # cada renovación entrega uno nuevo con su propio plazo

# Ata el consentimiento al navegador que lo vio: su valor es el nonce del pedido.
COOKIE_LOGIN = "documentos_login"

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


def registrar(app: FastAPI, config: Config, sellador: sellos.Sellos, idp: Google) -> None:
    """Agrega los endpoints a `app`. Va antes de montar `/documentos`, que atrapa
    todo pedido bajo esa ruta y le pide Bearer."""
    servidor = _Servidor(config, sellador, idp)
    emisor = config.emisor
    for url, endpoint, metodos in [
            (config.url_metadatos_recurso, servidor.metadatos_recurso, ["GET"]),
            (config.url_metadatos_servidor, servidor.metadatos_servidor, ["GET"]),
            (emisor + "/authorize", servidor.pedir_consentimiento, ["GET"]),
            (emisor + "/authorize", servidor.decidir, ["POST"]),
            (idp.redirect_uri, servidor.volver_del_idp, ["GET"]),
            (emisor + "/token", servidor.token, ["POST"])]:
        app.add_route(urlsplit(url).path, endpoint, methods=metodos)


class _Servidor:
    def __init__(self, config: Config, sellador: sellos.Sellos, idp: Google):
        self.config = config
        self.sellos = sellador
        self.idp = idp
        self._codigos_usados = _Usados(VIDA_CODIGO)
        self._states_usados = _Usados(VIDA_PEDIDO)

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
        ningún error salga hacia un URI que no está registrado. Uno válido muestra el
        consentimiento y pone la cookie de login con el nonce que lleva el pedido."""
        q = request.query_params
        error = self._validar(q)
        if error:
            return _error(400, *error)
        nonce = secrets.token_urlsafe(32)
        pedido = self.sellos.sellar(
            sellos.PEDIDO, dict({k: q[k] for k in _CAMPOS_DEL_PEDIDO}, nonce=nonce),
            vida=VIDA_PEDIDO)
        pagina = _CONSENTIMIENTO.format(
            host=html.escape(urlsplit(q["redirect_uri"]).netloc),
            action=html.escape(self.config.emisor + "/authorize"), pedido=html.escape(pedido))
        # La pantalla no se puede incrustar: el clic en «Aceptar» es del usuario.
        respuesta = HTMLResponse(pagina, headers={
            "Cache-Control": "no-store", "X-Frame-Options": "DENY",
            "Content-Security-Policy": "frame-ancestors 'none'"})
        # Lax y no Strict: el callback llega desde el proveedor de identidad como una
        # navegación de primer nivel, y con Strict el navegador no mandaría la cookie.
        respuesta.set_cookie(COOKIE_LOGIN, nonce, max_age=VIDA_PEDIDO,
                             path=urlsplit(self.config.emisor).path, secure=True,
                             httponly=True, samesite="lax")
        return respuesta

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
        """`POST /authorize`, la respuesta del usuario. Solo cuenta si viene del
        navegador que vio la pantalla: sin la cookie de login, un sitio ajeno podría
        enviar el formulario. Al aceptar, el `state` que va al proveedor de
        identidad es un sello nuevo, de un solo uso."""
        form = await request.form()
        try:
            pedido = self.sellos.abrir(sellos.PEDIDO, form.get("pedido"))
        except sellos.SelloInvalido:
            return _error(400, "invalid_request", "el pedido no es válido o venció")
        if not _del_navegador(request, pedido):
            return _error(400, "invalid_request", "el consentimiento es de otro navegador")
        if form.get("decision") == "aceptar":
            state = self.sellos.sellar(sellos.ESTADO, {
                "id": secrets.token_urlsafe(16), "pedido": pedido}, vida=VIDA_PEDIDO)
            return RedirectResponse(self.idp.url_de_login(state), status_code=302)
        return _a_claude(pedido, error="access_denied")

    def volver_del_idp(self, request: Request) -> Response:
        """El callback del proveedor de identidad. Síncrono: Starlette lo corre en
        un hilo, y el canje llama al proveedor."""
        q = request.query_params
        try:
            estado = self.sellos.abrir(sellos.ESTADO, q.get("state"))
        except sellos.SelloInvalido:
            return _error(400, "invalid_request", "el state no es válido o venció")
        pedido = estado["pedido"]
        # La cookie antes de gastar el `state`: si no, quien tenga el `state` podría
        # gastarlo e impedir el login del usuario de verdad.
        if not _del_navegador(request, pedido) or not self._states_usados.usar(estado["id"]):
            return _a_claude(pedido, error="access_denied")
        if q.get("error") or not q.get("code"):
            return _a_claude(pedido, error="access_denied")
        try:
            identidad = self.idp.canjear(q["code"])
        except (IdpRechazo, IdpNoResponde):
            return _a_claude(pedido, error="access_denied")
        usuario = {"sub": identidad.sub, "email": identidad.email,
                   "refresh_token": identidad.refresh_token}
        codigo = self.sellos.sellar(sellos.CODIGO, {
            "id": secrets.token_urlsafe(16), "pedido": pedido, "usuario": usuario},
            vida=VIDA_CODIGO)
        return _a_claude(pedido, code=codigo)

    async def token(self, request: Request) -> Response:
        """`POST /token`. Claude es un cliente público: sin secreto; PKCE protege el canje."""
        form = await request.form()
        if _texto(form, "client_id") != self.config.claude_client_id:
            return _error(401, "invalid_client", "client_id desconocido")
        if _texto(form, "grant_type") == "authorization_code":
            return self._canjear_codigo(form)
        if _texto(form, "grant_type") == "refresh_token":
            return await self._renovar(form)
        return _error(400, "unsupported_grant_type", "grant_type no soportado")

    def _canjear_codigo(self, form) -> Response:
        try:
            codigo = self.sellos.abrir(sellos.CODIGO, form.get("code"))
        except sellos.SelloInvalido:
            return _error(400, "invalid_grant", "el código no es válido o venció")
        pedido = codigo["pedido"]
        if (_texto(form, "redirect_uri") != pedido["redirect_uri"]
                or _texto(form, "client_id") != pedido["client_id"]
                or not _pkce_s256(_texto(form, "code_verifier"), pedido["code_challenge"])):
            return _error(400, "invalid_grant", "el código no corresponde a este pedido")
        if _texto(form, "resource") != pedido["resource"]:
            return _error(400, "invalid_target", "resource no es este servidor MCP")
        # Recién ahora: un canje que falla no gasta el código, así quien lo intercepte
        # sin el `code_verifier` no puede quemárselo a Claude.
        if not self._codigos_usados.usar(codigo["id"]):
            return _error(400, "invalid_grant", "el código ya se usó")
        return self._tokens(codigo["usuario"])

    async def _renovar(self, form) -> Response:
        """Entrega un refresh token nuevo, con su propio plazo. El anterior vale hasta
        el suyo: sin almacén, el servidor no puede invalidarlo ni detectar que se
        reutiliza. Una revocación en Google corta los dos en la renovación siguiente."""
        try:
            usuario = self.sellos.abrir(sellos.REFRESH, form.get("refresh_token"))
        except sellos.SelloInvalido:
            return _error(400, "invalid_grant", "el refresh token no es válido o venció")
        if "resource" in form and _texto(form, "resource") != self.config.mcp_url:
            return _error(400, "invalid_target", "resource no es este servidor MCP")
        try:
            # Fuera del event loop: la renovación llama al proveedor.
            identidad = await anyio.to_thread.run_sync(
                sesion.renovar, usuario["sub"], usuario["refresh_token"])
        except IdpRechazo:
            return _error(400, "invalid_grant", "el proveedor de identidad rechazó la sesión")
        except IdpNoResponde:
            return _error(503, "temporarily_unavailable",
                          "el proveedor de identidad no respondió")
        return self._tokens(dict(usuario, email=identidad.email))

    def _tokens(self, usuario: dict) -> JSONResponse:
        """El access token y un refresh token nuevo, sellado con `VIDA_REFRESH`."""
        refresh_token = self.sellos.sellar(sellos.REFRESH, usuario, vida=VIDA_REFRESH)
        access_token = self.sellos.emitir_access(
            self.config.emisor, self.config.mcp_url, sub=usuario["sub"],
            email=usuario["email"], idp=self.idp.nombre, refresh_idp=usuario["refresh_token"])
        return JSONResponse({"access_token": access_token, "token_type": "Bearer",
                             "expires_in": sellos.VIDA_ACCESS, "refresh_token": refresh_token},
                            headers={"Cache-Control": "no-store"})


class _Usados:
    """Los identificadores de un solo uso ya usados, de cada uno a su vencimiento.
    En memoria: alcanza con un solo proceso de mtia."""

    def __init__(self, vida: int):
        self._vida = vida
        self._usados: dict[str, float] = {}
        self._candado = threading.Lock()

    def usar(self, ident: str) -> bool:
        """Marca `ident` como usado. False si ya lo estaba."""
        with self._candado:
            ahora = sellos.ahora()
            for vencido in [k for k, vence in self._usados.items() if vence <= ahora]:
                del self._usados[vencido]
            if ident in self._usados:
                return False
            self._usados[ident] = ahora + self._vida
            return True


def _del_navegador(request: Request, pedido: dict) -> bool:
    """La cookie de login trae el nonce de `pedido`, comparado en tiempo constante."""
    cookie = request.cookies.get(COOKIE_LOGIN, "")
    return hmac.compare_digest(cookie.encode(), pedido["nonce"].encode())


def _texto(form, nombre: str) -> str | None:
    """El campo del formulario, o None si falta o llegó como archivo (multipart)."""
    valor = form.get(nombre)
    return valor if isinstance(valor, str) else None


def _pkce_s256(verificador: str | None, desafio: str) -> bool:
    if not verificador:
        return False
    digest = hashlib.sha256(verificador.encode()).digest()
    calculado = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return hmac.compare_digest(calculado, desafio)


def _a_claude(pedido: dict, **params) -> RedirectResponse:
    """302 al `redirect_uri` de Claude con `params` y su `state`."""
    uri = pedido["redirect_uri"]
    separador = "&" if "?" in uri else "?"
    return RedirectResponse(uri + separador + urlencode(dict(params, state=pedido["state"])),
                            status_code=302)


def _error(codigo: int, error: str, descripcion: str) -> JSONResponse:
    return JSONResponse({"error": error, "error_description": descripcion},
                        status_code=codigo, headers={"Cache-Control": "no-store"})
