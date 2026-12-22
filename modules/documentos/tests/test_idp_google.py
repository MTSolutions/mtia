"""Google detrás de `idp_google`, contra el doble de Google y por la interfaz del módulo."""
import dataclasses
import os
from urllib.parse import parse_qsl, urlsplit

import pytest

from modules.documentos import config, idp_google

from .conftest import (EMAIL, EMISOR, GOOGLE_CLIENT_ID, GOOGLE_SECRETO, REFRESH_GOOGLE, SUB,
                       clave_rsa)


@pytest.fixture
def ajustes(entorno):
    return config.leer(os.environ)


@pytest.fixture
def idp(ajustes):
    return idp_google.Google(ajustes)


def test_la_url_de_login_pide_openid_email_y_acceso_offline(idp, google):
    url = urlsplit(idp.url_de_login("el-state"))

    assert "%s://%s%s" % (url.scheme, url.netloc, url.path) == google.url + "/auth"
    assert dict(parse_qsl(url.query)) == {
        "client_id": GOOGLE_CLIENT_ID, "response_type": "code", "scope": "openid email",
        "access_type": "offline", "prompt": "consent",
        "redirect_uri": EMISOR + "/google/callback", "state": "el-state"}


def test_canjear_devuelve_la_identidad_del_id_token(idp, google):
    identidad = idp.canjear("4/codigo-de-google")

    assert (identidad.email, identidad.sub, identidad.refresh_token) == (
        EMAIL, SUB, REFRESH_GOOGLE)
    assert identidad.id_token == google.id_tokens[-1]
    assert google.pedidos == [{
        "grant_type": "authorization_code", "code": "4/codigo-de-google",
        "redirect_uri": EMISOR + "/google/callback", "client_id": GOOGLE_CLIENT_ID,
        "client_secret": GOOGLE_SECRETO}]


@pytest.mark.parametrize("emisor", ["accounts.google.com", "https://accounts.google.com"])
def test_valen_los_dos_emisores_de_google(idp, google, emisor):
    google.datos["iss"] = emisor

    assert idp.canjear("4/codigo").email == EMAIL


def test_id_token_con_otra_audiencia_se_rechaza(idp, google):
    google.datos["aud"] = "otro-cliente.apps.googleusercontent.com"

    with pytest.raises(idp_google.IdpRechazo):
        idp.canjear("4/codigo")


def test_id_token_firmado_con_otra_clave_se_rechaza(idp, google):
    google.clave = clave_rsa("otra")

    with pytest.raises(idp_google.IdpRechazo):
        idp.canjear("4/codigo")


@pytest.mark.parametrize("cambio", [{"email_verified": False}, {"email_verified": "true"},
                                    {"email": None}])
def test_id_token_sin_email_verificado_se_rechaza(idp, google, cambio):
    google.datos.update(cambio)

    with pytest.raises(idp_google.IdpRechazo):
        idp.canjear("4/codigo")


def test_id_token_de_otro_emisor_se_rechaza(idp, google):
    google.datos["iss"] = "https://emisor.ajeno.test"

    with pytest.raises(idp_google.IdpRechazo):
        idp.canjear("4/codigo")


def test_id_token_vencido_se_rechaza(idp, google, reloj):
    google.vida = 0

    with pytest.raises(idp_google.IdpRechazo):
        idp.canjear("4/codigo")


def test_sin_refresh_token_se_rechaza(idp, google):
    google.con_refresh = False

    with pytest.raises(idp_google.IdpRechazo):
        idp.canjear("4/codigo")


def test_renovar_con_invalid_grant_es_rechazo(idp, google):
    assert idp.renovar(REFRESH_GOOGLE).id_token == google.id_tokens[-1]
    assert google.renovaciones()[-1]["refresh_token"] == REFRESH_GOOGLE

    google.respuesta = (400, {"error": "invalid_grant"})
    with pytest.raises(idp_google.IdpRechazo):
        idp.renovar(REFRESH_GOOGLE)


@pytest.mark.parametrize("caida", ["5xx", "sin red"])
def test_google_caido_no_es_rechazo(ajustes, google, caida):
    if caida == "5xx":
        google.respuesta = (503, {"error": "backend_error"})
    else:
        ajustes = dataclasses.replace(ajustes, google_token_url="http://127.0.0.1:9/token")

    with pytest.raises(idp_google.IdpNoResponde):
        idp_google.Google(ajustes).renovar(REFRESH_GOOGLE)
