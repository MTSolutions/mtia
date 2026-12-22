"""`/authorize`: la validación del pedido de Claude, la pantalla de consentimiento y
la cookie de login que ata el consentimiento al navegador que lo vio."""
import io

import pytest

from .conftest import CLAUDE_REDIRECT, EMISOR, query, sin_query


def _error(r):
    assert r.status_code == 400
    assert "location" not in r.headers
    return r.json()["error"]


def test_pedido_valido_muestra_el_consentimiento_y_no_redirige(claude, google):
    r = claude.autorizar()

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "location" not in r.headers
    assert '<form method="post" action="%s/authorize">' % EMISOR in r.text
    assert '<button type="submit" name="decision" value="aceptar">' in r.text
    assert '<button type="submit" name="decision" value="rechazar">' in r.text
    assert "claude.ai" in r.text
    assert set(claude.campos_ocultos(r)) == {"pedido"}
    assert google.pedidos == []


def test_aceptar_redirige_a_google_con_un_state_que_no_es_el_pedido(claude, google):
    consentimiento = claude.autorizar()

    r = claude.decidir(consentimiento, "aceptar")

    assert r.status_code == 302
    assert sin_query(r.headers["location"]) == google.url + "/auth"
    q = query(r)
    assert (q["scope"], q["access_type"], q["prompt"]) == ("openid email", "offline", "consent")
    assert q["state"] and q["state"] != claude.campos_ocultos(consentimiento)["pedido"]


def test_rechazar_vuelve_a_claude_con_access_denied(claude):
    r = claude.decidir(claude.autorizar(), "rechazar")

    assert r.status_code == 302
    assert sin_query(r.headers["location"]) == CLAUDE_REDIRECT
    assert query(r) == {"error": "access_denied", "state": claude.state}


def test_redirect_uri_ajeno_es_400_sin_redireccion(claude):
    r = claude.autorizar(redirect_uri="https://atacante.invalid/callback")

    assert _error(r) == "invalid_request"
    assert "atacante" not in r.text


def test_client_id_ajeno_es_400(claude):
    assert _error(claude.autorizar(client_id="https://otro.cliente.test/cimd")) == "invalid_request"


@pytest.mark.parametrize("cambio", [{"code_challenge": None},
                                    {"code_challenge_method": "plain"},
                                    {"code_challenge_method": None}])
def test_sin_code_challenge_o_con_plain_es_400(claude, cambio):
    assert _error(claude.autorizar(**cambio)) == "invalid_request"


@pytest.mark.parametrize("cambio, error", [
    ({"state": None}, "invalid_request"),
    ({"resource": "https://otro.recurso.test/mcp"}, "invalid_target"),
    ({"resource": None}, "invalid_target"),
    ({"response_type": "token"}, "unsupported_response_type")])
def test_sin_state_o_con_otro_resource_es_400(claude, cambio, error):
    assert _error(claude.autorizar(**cambio)) == error


def test_pedido_sellado_alterado_es_400(claude, reloj):
    consentimiento = claude.autorizar()
    pedido = claude.campos_ocultos(consentimiento)["pedido"]

    assert _error(claude.decidir(consentimiento, pedido=pedido[:-4] + "AAAA")) == "invalid_request"
    reloj.avanzar(600)
    assert _error(claude.decidir(consentimiento)) == "invalid_request"


def _cookie_de_login(r):
    [cookie] = [c for c in r.headers.get_list("set-cookie") if c.startswith("documentos_login=")]
    return {a.strip().split("=")[0].lower(): a.strip().partition("=")[2]
            for a in cookie.split(";")}


def test_get_authorize_pone_la_cookie_de_login(claude):
    atributos = _cookie_de_login(claude.autorizar())

    assert len(atributos["documentos_login"]) >= 43
    assert {"httponly", "secure"} <= set(atributos)
    assert atributos["samesite"].lower() == "lax"
    assert atributos["path"] == "/documentos"
    assert atributos["max-age"] == "600"


@pytest.mark.parametrize("navegador", ["sin cookie", "con la cookie de otro /authorize"])
def test_post_authorize_sin_cookie_o_con_otra_es_400_sin_redirigir(claude, google, navegador):
    consentimiento = claude.autorizar()

    with claude.otro_navegador():
        if navegador != "sin cookie":
            claude.autorizar()
        assert _error(claude.decidir(consentimiento)) == "invalid_request"
    assert google.pedidos == []


@pytest.mark.parametrize("navegador", ["sin cookie", "con la cookie de otro /authorize"])
def test_callback_sin_cookie_o_con_otra_vuelve_con_access_denied_sin_llamar_a_google(
        claude, google, navegador):
    a_google = claude.decidir(claude.autorizar())

    with claude.otro_navegador():
        if navegador != "sin cookie":
            claude.autorizar()
        r = claude.volver_de_google(a_google)

    assert r.status_code == 302
    assert sin_query(r.headers["location"]) == CLAUDE_REDIRECT
    assert query(r) == {"error": "access_denied", "state": claude.state}
    assert google.pedidos == []


def test_el_mismo_state_dos_veces_no_emite_codigo(claude, google):
    a_google = claude.decidir(claude.autorizar())
    assert "code" in query(claude.volver_de_google(a_google))

    r = claude.volver_de_google(a_google)

    assert query(r) == {"error": "access_denied", "state": claude.state}
    assert len(google.pedidos) == 1


def test_un_callback_sin_cookie_no_gasta_el_state(claude):
    a_google = claude.decidir(claude.autorizar())
    with claude.otro_navegador():
        assert "code" not in query(claude.volver_de_google(a_google))

    r = claude.volver_de_google(a_google)

    assert sin_query(r.headers["location"]) == CLAUDE_REDIRECT
    assert query(r)["code"]


def test_el_pedido_sellado_no_sirve_como_state(claude, google):
    pedido = claude.campos_ocultos(claude.autorizar())["pedido"]

    r = claude.http.get(EMISOR + "/google/callback", params={"code": "4/codigo", "state": pedido})

    assert _error(r) == "invalid_request"
    assert google.pedidos == []


def test_un_archivo_en_pedido_es_400(claude, google):
    pedido = claude.campos_ocultos(claude.autorizar())["pedido"]

    r = claude.http.post(EMISOR + "/authorize", data={"decision": "aceptar"},
                         files={"pedido": ("pedido.txt", io.BytesIO(pedido.encode()))})

    assert _error(r) == "invalid_request"
    assert google.pedidos == []
