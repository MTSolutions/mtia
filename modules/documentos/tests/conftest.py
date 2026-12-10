"""La costura de los tests del módulo Documentos.

Los tests hablan MCP por HTTP (JSON-RPC sobre `POST /documentos/mcp`) con una
app FastAPI que monta el módulo, como lo hace Claude. Se reemplazan los bordes:
la sesión (`sesion.credencial`), docs-api (`httpx.MockTransport`), Google (un
servidor HTTP de verdad en 127.0.0.1) y el reloj (`sellos.ahora`).
"""
from __future__ import annotations

import base64
import functools
import hashlib
import html
import json
import re
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modules.documentos import montar, sellos, sesion

ORIGEN = "https://conector.verificacion.test"
RUTA = "/documentos/mcp"
MCP_URL = ORIGEN + RUTA
DOCS_API_URL = "http://docs-api.test"
GOOGLE_CLIENT_ID = "cliente-de-pruebas.apps.googleusercontent.com"
GOOGLE_SECRETO = "secreto-de-google-de-pruebas"  # noqa: secreto -- de mentira
CLAVE_SELLADO = "clave-de-sellado-de-pruebas-de-32-bytes-o-mas"  # noqa: secreto -- de mentira
EMISOR = ORIGEN + "/documentos"
SUB = "110000000000000001"
EMAIL = "usuario@mtechsol.com"
REFRESH_GOOGLE = "1//refresh-token-de-google-de-pruebas"  # noqa: secreto -- de mentira
KID = "clave-de-pruebas"
URL_SUBIDA = "https://portal.test/docs-api/docs/subidas/token-de-subida"
# Los valores por omisión del módulo: los del documento de metadatos de cliente de Claude.
CLAUDE_CLIENT_ID = "https://claude.ai/oauth/mcp-oauth-client-metadata"
CLAUDE_REDIRECT = "https://claude.ai/api/mcp/auth_callback"
# La cabecera del 401: dice dónde están los metadatos del recurso (RFC 9728).
WWW_AUTHENTICATE = ('Bearer resource_metadata="%s/.well-known/oauth-protected-resource'
                    '/documentos/mcp"' % ORIGEN)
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


def crear_subida(mcp, docs_api, bearer):
    """`crear_subida` con `bearer`, con docs-api respondiendo una URL. Devuelve la
    respuesta HTTP, el resultado y el `Authorization` que recibió docs-api."""
    docs_api.responder("POST", "/docs/subidas", httpx.Response(200, json={
        "url": URL_SUBIDA, "expires_at": "2026-12-10T17:15:00Z", "coleccion": "subidos",
        "stem": "x"}))
    antes = len(docs_api.pedidos)
    mcp.iniciar(bearer=bearer)
    r, resultado = mcp.llamar("crear_subida", {"slug": "x"}, bearer=bearer)
    [pedido] = docs_api.pedidos[antes:]
    return r, resultado, pedido.headers["authorization"]


def _credencial(bearer):
    if bearer != BEARER:
        raise sesion.SesionInvalida("Bearer desconocido para el test")
    return ID_TOKEN


@functools.cache
def clave_rsa(nombre="google"):
    """Una clave RSA de prueba por nombre: la de Google y, para un test, otra."""
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


class Google:
    """El doble de Google: firma ID tokens RS256 con la hora de `sellos.ahora()`.
    Anota cada pedido a su endpoint de token; el test le programa el usuario
    (`datos`), la vida del ID token, la clave con que firma, si entrega refresh
    token y una respuesta fija del endpoint de token (`respuesta`)."""

    def __init__(self, url):
        self.url = url
        self.pedidos: list[dict] = []
        self.id_tokens: list[str] = []
        self.datos = {"iss": "https://accounts.google.com", "aud": GOOGLE_CLIENT_ID,
                      "sub": SUB, "email": EMAIL, "email_verified": True}
        self.vida = 3600
        self.clave = clave_rsa()
        self.con_refresh = True
        self.respuesta: tuple[int, dict] | None = None

    def id_token(self):
        emitido = int(sellos.ahora())
        token = jwt.encode(dict(self.datos, iat=emitido, exp=emitido + self.vida), self.clave,
                           algorithm="RS256", headers={"kid": KID})
        self.id_tokens.append(token)
        return token

    def token(self, form):
        self.pedidos.append(form)
        if self.respuesta:
            return self.respuesta
        cuerpo = {"access_token": "ya29.de-pruebas", "token_type": "Bearer",  # noqa: secreto
                  "expires_in": 3599, "id_token": self.id_token()}
        if form.get("grant_type") == "authorization_code" and self.con_refresh:
            cuerpo["refresh_token"] = REFRESH_GOOGLE
        return 200, cuerpo

    def renovaciones(self):
        return [p for p in self.pedidos if p.get("grant_type") == "refresh_token"]


class _AtenderGoogle(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/certs":
            return self._responder(404, {})
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(clave_rsa().public_key()))
        self._responder(200, {"keys": [dict(jwk, kid=KID, use="sig", alg="RS256")]})

    def do_POST(self):
        if self.path != "/token":
            return self._responder(404, {})
        largo = int(self.headers.get("Content-Length") or 0)
        self._responder(*self.server.google.token(dict(parse_qsl(self.rfile.read(largo).decode()))))

    def _responder(self, codigo, cuerpo):
        datos = json.dumps(cuerpo).encode()
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(datos)))
        self.end_headers()
        self.wfile.write(datos)

    def log_message(self, *args):
        pass


def query(respuesta):
    """Los parámetros de la URL a la que redirige `respuesta`."""
    return dict(parse_qsl(urlsplit(respuesta.headers["location"]).query))


def sin_query(url):
    return url.split("?", 1)[0]


class Claude:
    """Claude como cliente OAuth del conector. Cada paso del login se puede llamar suelto."""

    def __init__(self, http):
        self.http = http
        self.verificador = "verificador-pkce-de-claude-con-mas-de-43-caracteres"
        self.state = "state-de-claude"

    def desafio(self):
        digest = hashlib.sha256(self.verificador.encode()).digest()
        return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()

    def autorizar(self, **cambios):
        """`GET /authorize`. Un cambio en None quita el parámetro."""
        params = {"response_type": "code", "client_id": CLAUDE_CLIENT_ID,
                  "redirect_uri": CLAUDE_REDIRECT, "code_challenge": self.desafio(),
                  "code_challenge_method": "S256", "state": self.state, "resource": MCP_URL,
                  "scope": "offline_access"}
        params.update(cambios)
        return self.http.get(EMISOR + "/authorize",
                             params={k: v for k, v in params.items() if v is not None})

    @staticmethod
    def campos_ocultos(consentimiento):
        return {nombre: html.unescape(valor) for nombre, valor in re.findall(
            r'<input type="hidden" name="([^"]+)" value="([^"]*)">', consentimiento.text)}

    def decidir(self, consentimiento, decision="aceptar", **cambios):
        """Envía el formulario de la pantalla de consentimiento."""
        campos = dict(self.campos_ocultos(consentimiento), decision=decision, **cambios)
        return self.http.post(EMISOR + "/authorize", data=campos)

    def volver_de_google(self, a_google, **params):
        """El usuario vuelve de Google al callback con un código, o con lo que diga `params`."""
        return self.http.get(EMISOR + "/google/callback", params=dict(
            {"code": "4/codigo-de-google", "state": query(a_google)["state"]}, **params))

    @contextmanager
    def otro_navegador(self):
        """El bloque corre en un navegador sin cookies; al salir vuelven las de antes."""
        antes = type(self.http.cookies)(self.http.cookies)
        self.http.cookies = {}
        try:
            yield
        finally:
            self.http.cookies = antes

    def hasta_el_codigo(self):
        """`/authorize`, el consentimiento y Google: la redirección a Claude con el código."""
        return self.volver_de_google(self.decidir(self.autorizar()))

    def canjear(self, a_claude, **cambios):
        """`/token` con el código de la redirección a Claude. Un cambio en None quita el campo."""
        return self.token(**dict({
            "grant_type": "authorization_code", "code": query(a_claude).get("code"),
            "redirect_uri": CLAUDE_REDIRECT, "code_verifier": self.verificador,
            "client_id": CLAUDE_CLIENT_ID, "resource": MCP_URL}, **cambios))

    def token(self, **form):
        return self.http.post(EMISOR + "/token",
                              data={k: v for k, v in form.items() if v is not None})

    def renovar(self, refresh_token, **cambios):
        """`/token` con `grant_type=refresh_token`. Un cambio en None quita el campo."""
        return self.token(**dict({
            "grant_type": "refresh_token", "refresh_token": refresh_token,
            "client_id": CLAUDE_CLIENT_ID, "resource": MCP_URL}, **cambios))

    def iniciar_sesion(self):
        """El login completo. Devuelve la respuesta de `/token`."""
        r = self.canjear(self.hasta_el_codigo())
        assert r.status_code == 200, r.text
        return r.json()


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
def google():
    servidor = ThreadingHTTPServer(("127.0.0.1", 0), _AtenderGoogle)
    servidor.google = Google("http://127.0.0.1:%d" % servidor.server_port)
    # Con el intervalo por omisión (0,5 s), `shutdown` demora cada test medio segundo.
    threading.Thread(target=servidor.serve_forever, args=(0.01,), daemon=True).start()
    yield servidor.google
    servidor.shutdown()
    servidor.server_close()


@pytest.fixture
def entorno(monkeypatch, google):
    """Las variables obligatorias del módulo y los endpoints del doble de Google."""
    for nombre, valor in {"DOCS_API_URL": DOCS_API_URL, "DOCUMENTOS_MCP_URL": MCP_URL,
                          "DOCS_GOOGLE_CLIENT_ID": GOOGLE_CLIENT_ID,
                          "DOCS_GOOGLE_CLIENT_SECRET": GOOGLE_SECRETO,
                          "DOCUMENTOS_CLAVE_SELLADO": CLAVE_SELLADO,
                          "DOCUMENTOS_GOOGLE_AUTH_URL": google.url + "/auth",
                          "DOCUMENTOS_GOOGLE_TOKEN_URL": google.url + "/token",
                          "DOCUMENTOS_GOOGLE_JWKS_URL": google.url + "/certs"}.items():
        monkeypatch.setenv(nombre, valor)


@pytest.fixture
def app(entorno, monkeypatch, docs_api):
    """La app con el doble de la sesión, que acepta solo `BEARER`."""
    monkeypatch.setattr(sesion, "credencial", _credencial)
    return _app(docs_api)


@pytest.fixture
def app_real(entorno, docs_api):
    """La app con la `credencial` real: acepta el access token que entrega `/token`."""
    return _app(docs_api)


def _app(docs_api):
    """Una app nueva por test: `session_manager.run()` se abre una sola vez por servidor."""
    servidor = None

    @asynccontextmanager
    async def lifespan(_app):
        async with servidor.session_manager.run():
            yield

    app = FastAPI(lifespan=lifespan)
    servidor = montar(app, transport=httpx.MockTransport(docs_api))
    return app


@pytest.fixture
def http(app):
    with TestClient(app, base_url=ORIGEN, follow_redirects=False) as http:
        yield http


@pytest.fixture
def mcp(http):
    return ClienteMcp(http)


@pytest.fixture
def claude(http):
    return Claude(http)


@pytest.fixture
def http_real(app_real):
    with TestClient(app_real, base_url=ORIGEN, follow_redirects=False) as http:
        yield http


@pytest.fixture
def mcp_real(http_real):
    return ClienteMcp(http_real)


@pytest.fixture
def claude_real(http_real):
    return Claude(http_real)
