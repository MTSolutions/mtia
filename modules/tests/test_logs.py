"""Lo que mtia deja en sus logs: ni la query de un pedido ni el texto de una pregunta.

La app se arranca como la arranca el contenedor: el `CMD` del Dockerfile (uvicorn),
en 127.0.0.1 y un puerto libre. Así el test ve el access log de uvicorn y el log de
la app tal como quedan en `docker logs`, y queda en rojo si `api.py` deja de poner
el filtro del access log. Google, Ollama y mtapi2 son dobles HTTP en 127.0.0.1.
"""
from __future__ import annotations

import base64
import html
import json
import os
import re
import secrets
import socket
import subprocess
import threading
import time
import xmlrpc.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, unquote_plus, urlsplit

import httpx
import jwt
import pytest

APP = Path(__file__).resolve().parents[2]
MCP_URL = "https://conector.pruebas.test/documentos/mcp"
JWT_SECRET = "secreto-de-pruebas-" + secrets.token_hex(32)  # noqa: secreto -- de mentira
LOGIN = "operador-de-pruebas"
EQUIPO = "Equipo de pruebas"
RESPUESTA = "Respuesta del doble de Ollama"


def marca(nombre):
    """Un valor de prueba único que no cambia al ir en una URL."""
    return f"{nombre}-{secrets.token_hex(6)}"


class _Dobles(BaseHTTPRequestHandler):
    """Google (su token rechaza el canje), Ollama (pide `oee` y `compare_periods` sin
    `period_b`, que termina en ToolError) y mtapi2 (una planta con un equipo)."""

    MTAPI = {"getplants": [{"id": 1, "name": "Planta de pruebas"}],
             "devtree_named": {"type": "plant", "id": 1, "name": "Planta de pruebas",
                               "devs": [{"type": "dev", "id": 10, "name": EQUIPO}]},
             "oee": 0.85}

    def do_POST(self):
        cuerpo = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/google/token":
            self.server.canjes.append(dict(parse_qsl(cuerpo.decode())).get("code"))
            return self._enviar(400, "application/json", b'{"error": "invalid_grant"}')
        if self.path == "/mtapi2":
            _, metodo = xmlrpc.client.loads(cuerpo)
            respuesta = xmlrpc.client.dumps((self.MTAPI[metodo],), methodresponse=True)
            return self._enviar(200, "text/xml", respuesta.encode())
        if self.path == "/api/chat":
            return self._ollama(json.loads(cuerpo))
        self._enviar(404, "application/json", b"{}")

    def _ollama(self, pedido):
        mensajes = pedido.get("messages") or []
        self.server.preguntas.extend(m["content"] for m in mensajes if m["role"] == "user")
        if pedido.get("stream"):
            lineas = [{"message": {"role": "assistant", "content": RESPUESTA}}, {"done": True}]
            cuerpo = "".join(json.dumps(l) + "\n" for l in lineas)
            return self._enviar(200, "application/x-ndjson", cuerpo.encode())
        if any(m["role"] == "tool" for m in mensajes):
            mensaje = {"role": "assistant", "content": "listo"}
        else:
            mensaje = {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "oee", "arguments": {"node": EQUIPO, "period": "hoy"}}},
                {"function": {"name": "compare_periods",
                              "arguments": {"node": EQUIPO, "period_a": "hoy"}}}]}
        self._enviar(200, "application/json", json.dumps({"message": mensaje}).encode())

    def _enviar(self, codigo, tipo, cuerpo):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def dobles():
    servidor = ThreadingHTTPServer(("127.0.0.1", 0), _Dobles)
    servidor.canjes, servidor.preguntas = [], []
    servidor.url = "http://127.0.0.1:%d" % servidor.server_port
    threading.Thread(target=servidor.serve_forever, args=(0.01,), daemon=True).start()
    yield servidor
    servidor.shutdown()
    servidor.server_close()


def _cmd_del_dockerfile(puerto):
    [cmd] = [l for l in (APP / "Dockerfile").read_text().splitlines() if l.startswith("CMD")]
    argv = json.loads(cmd[len("CMD"):])
    for opcion, valor in (("--host", "127.0.0.1"), ("--port", str(puerto))):
        argv[argv.index(opcion) + 1] = valor
    return argv


def _puerto_libre():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Mtia:
    """El proceso de uvicorn; `log()` es todo lo que escribió en stdout y stderr."""

    def __init__(self, dobles, salida):
        puerto = _puerto_libre()
        self.url = f"http://127.0.0.1:{puerto}"
        self.salida = salida
        entorno = dict(os.environ, **{
            "JWT_SECRET": JWT_SECRET,
            "MODELS_DIR": str(salida.parent),   # sin modelos: solo tiene el log
            "DATABASE_URL": "postgresql://pruebas@127.0.0.1/pruebas",
            "LLM_PROVIDER": "ollama", "OLLAMA_URL": dobles.url,
            "MTAPI2_URL": dobles.url + "/mtapi2",
            "DOCS_API_URL": dobles.url + "/docs-api",
            "DOCUMENTOS_MCP_URL": MCP_URL,
            "DOCS_GOOGLE_CLIENT_ID": "cliente-de-pruebas.apps.googleusercontent.com",
            "DOCS_GOOGLE_CLIENT_SECRET": "secreto-de-google-de-pruebas",  # noqa: secreto
            "DOCUMENTOS_CLAVE_SELLADO": base64.urlsafe_b64encode(os.urandom(32)).decode(),
            "DOCUMENTOS_GOOGLE_AUTH_URL": dobles.url + "/google/auth",
            "DOCUMENTOS_GOOGLE_TOKEN_URL": dobles.url + "/google/token",
            "DOCUMENTOS_GOOGLE_JWKS_URL": dobles.url + "/google/certs",
            "PYTHONUNBUFFERED": "1"})
        for nombre in ("DOCUMENTOS_CLAUDE_CLIENT_ID", "DOCUMENTOS_CLAUDE_REDIRECT_URI"):
            entorno.pop(nombre, None)
        with open(salida, "wb") as f:
            self.proc = subprocess.Popen(_cmd_del_dockerfile(puerto), cwd=APP, env=entorno,
                                         stdout=f, stderr=subprocess.STDOUT)
        self._esperar()

    def _esperar(self):
        limite = time.monotonic() + 60
        while time.monotonic() < limite:
            assert self.proc.poll() is None, "mtia no arrancó:\n" + self.log()[-2000:]
            try:
                if httpx.get(self.url + "/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        pytest.fail("mtia no respondió /health en 60 s:\n" + self.log()[-2000:])

    def log(self):
        return self.salida.read_text(errors="replace")

    def detener(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


@pytest.fixture(scope="module")
def mtia(dobles, tmp_path_factory):
    app = Mtia(dobles, tmp_path_factory.mktemp("mtia") / "salida.log")
    yield app
    app.detener()


def lineas_con(log, valor):
    """Las líneas del log con `valor`, tal cual o con el escape de la URL deshecho."""
    return [l for l in log.splitlines() if valor in l or valor in unquote_plus(l)]


def test_callback_de_google_sin_code_ni_state_en_el_log(mtia, dobles):
    code = marca("codigo")
    with httpx.Client(base_url=mtia.url, follow_redirects=False) as http:
        emisor = urlsplit(MCP_URL).path.rsplit("/", 1)[0]
        r = http.get(emisor + "/authorize", params={
            "response_type": "code",
            "client_id": "https://claude.ai/oauth/mcp-oauth-client-metadata",
            "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
            "code_challenge": "c" * 43, "code_challenge_method": "S256",
            "state": "state-de-claude", "resource": MCP_URL})
        assert r.status_code == 200, r.text
        campos = {nombre: html.unescape(valor) for nombre, valor in re.findall(
            r'<input type="hidden" name="([^"]+)" value="([^"]*)">', r.text)}
        # La cookie del login es `Secure`: httpx no la manda sola por http.
        cookie = {"Cookie": r.headers["set-cookie"].split(";")[0]}
        r = http.post(emisor + "/authorize", headers=cookie,
                      data=dict(campos, decision="aceptar"))
        a_google = dict(parse_qsl(urlsplit(r.headers["location"]).query))
        ruta = urlsplit(a_google["redirect_uri"]).path
        state = a_google["state"]
        r = http.get(ruta, headers=cookie, params={"code": code, "state": state})

    assert r.status_code == 302
    assert code in dobles.canjes                       # el callback usó el code
    log = mtia.log()
    assert re.search(r'"GET %s HTTP/1\.1" 302\b' % re.escape(ruta), log)
    assert lineas_con(log, code) == []
    assert lineas_con(log, state) == []


def test_pregunta_del_plantagent_fuera_del_log_y_auditoria_completa(mtia, dobles):
    principio, final = marca("inicio"), marca("final")
    pregunta = f"{principio} ¿cuál fue el OEE de hoy? {final}"
    token = jwt.encode({"client": "pruebas", "login": LOGIN, "sub": "1"}, JWT_SECRET,
                       algorithm="HS512")
    r = httpx.post(mtia.url + "/plantagent/chat", timeout=60,
                   headers={"Authorization": "JWT " + token},
                   params={"client": "pruebas", "plant_id": 1, "question": pregunta})

    assert r.status_code == 200
    assert RESPUESTA in r.text and "event: done" in r.text
    assert any(pregunta in p for p in dobles.preguntas)
    log = mtia.log()
    assert lineas_con(log, principio) == []
    assert lineas_con(log, final) == []
    for herramienta in ("oee", "compare_periods"):
        assert any(f"plantagent tool {herramienta} login={LOGIN} " in l
                   and re.search(r" \d+\.\d{2}s$", l) for l in log.splitlines()), herramienta


def test_pregunta_del_rag_fuera_del_access_log(mtia):
    pregunta = marca("pregunta-rag")
    r = httpx.post(mtia.url + "/rag/chat", params={"question": pregunta})

    assert r.status_code == 401
    log = mtia.log()
    assert re.search(r'"POST /rag/chat HTTP/1\.1" 401\b', log)
    assert lineas_con(log, pregunta) == []
