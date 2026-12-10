"""El callback de Google y `/token`: el canje del código y la renovación."""
import base64

import jwt
import pytest

from .conftest import (CLAUDE_CLIENT_ID, CLAUDE_REDIRECT, EMAIL, EMISOR, MCP_URL, REFRESH_GOOGLE,
                       URL_SUBIDA, WWW_AUTHENTICATE, crear_subida, objeto, query, sin_query)


def _error(r, codigo=400):
    assert r.status_code == codigo, r.text
    return r.json()["error"]


def test_el_codigo_se_canjea_por_access_y_refresh_token(claude):
    a_claude = claude.hasta_el_codigo()
    assert a_claude.status_code == 302
    assert sin_query(a_claude.headers["location"]) == CLAUDE_REDIRECT
    assert query(a_claude)["state"] == claude.state

    r = claude.canjear(a_claude)

    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-store"
    tokens = r.json()
    assert tokens["token_type"] == "Bearer"
    assert tokens["expires_in"] == 3600
    assert tokens["refresh_token"]
    datos = jwt.decode(tokens["access_token"], options={"verify_signature": False})
    assert (datos["email"], datos["idp"], datos["iss"], datos["aud"]) == (
        EMAIL, "google", EMISOR, MCP_URL)


def test_code_verifier_que_no_corresponde_es_invalid_grant(claude):
    r = claude.canjear(claude.hasta_el_codigo(), code_verifier="otro-verificador-" + "x" * 40)

    assert _error(r) == "invalid_grant"


def test_el_mismo_codigo_dos_veces_es_invalid_grant(claude):
    a_claude = claude.hasta_el_codigo()
    assert claude.canjear(a_claude).status_code == 200

    assert _error(claude.canjear(a_claude)) == "invalid_grant"


def test_codigo_de_mas_de_60_segundos_es_invalid_grant(claude, reloj):
    a_claude = claude.hasta_el_codigo()
    reloj.avanzar(61)

    assert _error(claude.canjear(a_claude)) == "invalid_grant"


def test_client_id_ajeno_es_invalid_client(claude):
    a_claude = claude.hasta_el_codigo()
    ajeno = "https://otro.cliente.test/cimd"

    assert _error(claude.canjear(a_claude, client_id=ajeno), 401) == "invalid_client"
    refresh_token = claude.canjear(a_claude).json()["refresh_token"]
    assert _error(claude.renovar(refresh_token, client_id=ajeno), 401) == "invalid_client"


def test_otro_redirect_uri_es_invalid_grant(claude):
    r = claude.canjear(claude.hasta_el_codigo(), redirect_uri="https://atacante.invalid/cb")

    assert _error(r) == "invalid_grant"


def test_otro_resource_es_invalid_target(claude):
    r = claude.canjear(claude.hasta_el_codigo(), resource="https://otro.recurso.test/mcp")

    assert _error(r) == "invalid_target"


def test_un_refresh_token_no_vale_como_codigo(claude):
    refresh_token = claude.iniciar_sesion()["refresh_token"]

    r = claude.canjear(claude.hasta_el_codigo(), code=refresh_token)

    assert _error(r) == "invalid_grant"


def test_otro_grant_type_es_unsupported_grant_type(claude):
    r = claude.token(grant_type="password", client_id=CLAUDE_CLIENT_ID)

    assert _error(r) == "unsupported_grant_type"


@pytest.mark.parametrize("caso", ["google rechaza el canje", "google no entrega refresh",
                                  "el usuario cancela en google"])
def test_si_google_rechaza_el_canje_claude_recibe_access_denied(claude, google, caso):
    a_google = claude.decidir(claude.autorizar())
    if caso == "google rechaza el canje":
        google.respuesta = (400, {"error": "invalid_grant"})
        r = claude.volver_de_google(a_google)
    elif caso == "google no entrega refresh":
        google.con_refresh = False
        r = claude.volver_de_google(a_google)
    else:
        r = claude.volver_de_google(a_google, code=None, error="access_denied")

    assert r.status_code == 302
    assert sin_query(r.headers["location"]) == CLAUDE_REDIRECT
    assert query(r) == {"error": "access_denied", "state": claude.state}


def test_callback_con_state_alterado_es_400_sin_redireccion(claude, google):
    a_google = claude.decidir(claude.autorizar())
    state = query(a_google)["state"]

    r = claude.http.get(EMISOR + "/google/callback",
                        params={"code": "4/codigo", "state": state[:-4] + "AAAA"})

    assert r.status_code == 400
    assert "location" not in r.headers
    assert google.pedidos == []


def test_la_renovacion_entrega_un_access_token_que_sirve(claude_real, mcp_real, docs_api, google):
    tokens = claude_real.iniciar_sesion()
    antes = len(google.renovaciones())

    r = claude_real.renovar(tokens["refresh_token"])

    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-store"
    nuevos = r.json()
    assert nuevos["refresh_token"] == tokens["refresh_token"]
    assert nuevos["access_token"] != tokens["access_token"]
    assert [p["refresh_token"] for p in google.renovaciones()[antes:]] == [REFRESH_GOOGLE]
    r, resultado, autorizacion = crear_subida(mcp_real, docs_api, nuevos["access_token"])
    assert r.status_code == 200
    assert objeto(resultado)["url"] == URL_SUBIDA
    assert autorizacion == "Bearer " + google.id_tokens[-1]


def test_si_google_revoca_la_renovacion_es_invalid_grant_y_la_herramienta_401(
        claude_real, mcp_real, docs_api, google):
    tokens = claude_real.iniciar_sesion()
    assert crear_subida(mcp_real, docs_api, tokens["access_token"])[0].status_code == 200
    google.respuesta = (400, {"error": "invalid_grant"})

    assert _error(claude_real.renovar(tokens["refresh_token"])) == "invalid_grant"
    r, _ = mcp_real.llamar("crear_subida", {"slug": "x"}, bearer=tokens["access_token"])
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == WWW_AUTHENTICATE


def test_si_google_no_responde_la_renovacion_es_503(claude, google):
    tokens = claude.iniciar_sesion()
    google.respuesta = (503, {"error": "backend_error"})

    assert claude.renovar(tokens["refresh_token"]).status_code == 503
    google.respuesta = None
    assert claude.renovar(tokens["refresh_token"]).status_code == 200


def test_el_refresh_token_no_contiene_el_de_google(claude):
    refresh_token = claude.iniciar_sesion()["refresh_token"]

    assert REFRESH_GOOGLE not in refresh_token
    assert REFRESH_GOOGLE.encode() not in base64.urlsafe_b64decode(refresh_token)


def test_refresh_token_con_un_byte_cambiado_es_invalid_grant(claude):
    refresh_token = claude.iniciar_sesion()["refresh_token"]
    crudo = bytearray(base64.urlsafe_b64decode(refresh_token))
    crudo[len(crudo) // 2] ^= 1

    r = claude.renovar(base64.urlsafe_b64encode(bytes(crudo)).decode())

    assert _error(r) == "invalid_grant"


def test_el_grt_del_access_token_no_vale_como_refresh_token(claude):
    access_token = claude.iniciar_sesion()["access_token"]
    grt = jwt.decode(access_token, options={"verify_signature": False})["grt"]

    assert _error(claude.renovar(grt)) == "invalid_grant"


def test_renovar_para_otro_resource_es_invalid_target(claude):
    refresh_token = claude.iniciar_sesion()["refresh_token"]

    assert _error(claude.renovar(refresh_token, resource="https://otro.recurso.test/mcp")) == (
        "invalid_target")
    assert claude.renovar(refresh_token, resource=None).status_code == 200
