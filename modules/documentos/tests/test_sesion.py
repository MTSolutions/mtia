"""La sesión real: del access token que entrega `/token` al ID token de Google que recibe docs-api."""
import pytest

from modules.documentos import sellos, sesion

from .conftest import (CLAVE_SELLADO, EMAIL, EMISOR, REFRESH_GOOGLE, SUB, URL_SUBIDA,
                       WWW_AUTHENTICATE, crear_subida, objeto)


def _es_401(mcp, bearer):
    r, _ = mcp.llamar("crear_subida", {"slug": "x"}, bearer=bearer)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == WWW_AUTHENTICATE


def test_login_completo_y_crear_subida_con_el_id_token_de_google(claude_real, mcp_real, docs_api,
                                                                 google):
    access_token = claude_real.iniciar_sesion()["access_token"]

    r, resultado, autorizacion = crear_subida(mcp_real, docs_api, access_token)

    assert r.status_code == 200
    assert not resultado.get("isError")
    assert objeto(resultado)["url"] == URL_SUBIDA
    assert autorizacion == "Bearer " + google.id_tokens[-1]
    assert access_token not in autorizacion


def test_el_id_token_guardado_se_reusa_mientras_este_vigente(claude_real, mcp_real, docs_api,
                                                             google, reloj):
    access_token = claude_real.iniciar_sesion()["access_token"]

    primera = crear_subida(mcp_real, docs_api, access_token)[2]
    segunda = crear_subida(mcp_real, docs_api, access_token)[2]
    assert primera == segunda
    assert len(google.renovaciones()) == 1

    # Al ID token le quedan 59 segundos: no alcanza y se pide otro.
    reloj.avanzar(3600 - 59)
    tercera = crear_subida(mcp_real, docs_api, access_token)[2]
    assert tercera != primera
    assert len(google.renovaciones()) == 2


def test_access_token_vencido_es_401(claude_real, mcp_real, docs_api, reloj):
    access_token = claude_real.iniciar_sesion()["access_token"]
    reloj.avanzar(3600)

    _es_401(mcp_real, access_token)
    assert docs_api.pedidos == []


def test_access_token_de_otro_resource_es_401(app_real, mcp_real, docs_api, reloj):
    access_token = sellos.Sellos(CLAVE_SELLADO).emitir_access(
        EMISOR, "https://otro.recurso.test/mcp", sub=SUB, email=EMAIL, idp="google",
        refresh_idp=REFRESH_GOOGLE)

    _es_401(mcp_real, access_token)
    assert docs_api.pedidos == []


@pytest.mark.parametrize("bearer", [
    "cualquier-cosa",
    "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiIxIn0.firma",
    "",
    sellos.Sellos("otra-clave").emitir_access(
        EMISOR, EMISOR + "/mcp", sub=SUB, email=EMAIL, idp="google", refresh_idp=REFRESH_GOOGLE),
])
def test_un_bearer_que_no_es_de_este_servidor_se_rechaza(app_real, bearer):
    with pytest.raises(sesion.SesionInvalida):
        sesion.credencial(bearer)
