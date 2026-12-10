"""El callback de Google y `/token`: el canje del código y la renovación."""
import jwt
import pytest

from .conftest import CLAUDE_CLIENT_ID, CLAUDE_REDIRECT, EMAIL, EMISOR, MCP_URL, query, sin_query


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
    r = claude.canjear(claude.hasta_el_codigo(), client_id="https://otro.cliente.test/cimd")

    assert _error(r, 401) == "invalid_client"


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
