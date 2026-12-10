"""Los sellos y el access token, por la interfaz de `sellos`, sin HTTP."""
import base64

import pytest

from modules.documentos import sellos

from .conftest import CLAVE_SELLADO, MCP_URL

EMISOR = MCP_URL.rsplit("/", 1)[0]
REFRESH_GOOGLE = "1//refresh-token-de-google-de-pruebas"  # noqa: secreto -- de mentira


@pytest.fixture
def s():
    return sellos.Sellos(CLAVE_SELLADO)


def _access(s):
    return s.emitir_access(EMISOR, MCP_URL, sub="110000000000000001",
                           email="usuario@mtechsol.com", idp="google",
                           refresh_idp=REFRESH_GOOGLE)


def test_lo_sellado_se_abre_con_la_misma_clave(s):
    sello = s.sellar(sellos.CODIGO, {"a": 1, "b": "dos"})

    assert sellos.Sellos(CLAVE_SELLADO).abrir(sellos.CODIGO, sello) == {"a": 1, "b": "dos"}


def test_un_byte_cambiado_no_abre(s):
    sello = s.sellar(sellos.REFRESH, {"a": 1})
    crudo = bytearray(base64.urlsafe_b64decode(sello))
    crudo[len(crudo) // 2] ^= 1
    alterado = base64.urlsafe_b64encode(bytes(crudo)).decode()

    with pytest.raises(sellos.SelloInvalido):
        s.abrir(sellos.REFRESH, alterado)


def test_otra_clave_no_abre(s):
    sello = sellos.Sellos("otra-clave").sellar(sellos.REFRESH, {"a": 1})

    with pytest.raises(sellos.SelloInvalido):
        s.abrir(sellos.REFRESH, sello)


@pytest.mark.parametrize("tipo, como", [
    (sellos.REFRESH, sellos.CODIGO), (sellos.GRT, sellos.REFRESH),
    (sellos.PEDIDO, sellos.CODIGO), (sellos.CODIGO, sellos.PEDIDO)])
def test_un_tipo_no_vale_como_otro(s, tipo, como):
    sello = s.sellar(tipo, {"a": 1})

    with pytest.raises(sellos.SelloInvalido):
        s.abrir(como, sello)


def test_un_sello_vencido_no_abre(s, reloj):
    sello = s.sellar(sellos.CODIGO, {"a": 1}, vida=60)
    reloj.avanzar(59)
    assert s.abrir(sellos.CODIGO, sello) == {"a": 1}

    reloj.avanzar(1)
    with pytest.raises(sellos.SelloInvalido):
        s.abrir(sellos.CODIGO, sello)


def test_el_sello_no_contiene_el_dato_en_claro_ni_en_base64(s):
    sello = s.sellar(sellos.REFRESH, {"refresh_token": REFRESH_GOOGLE})

    assert REFRESH_GOOGLE not in sello
    assert REFRESH_GOOGLE.encode() not in base64.urlsafe_b64decode(sello)


def test_el_access_token_trae_email_e_idp(s, reloj):
    datos = s.leer_access(_access(s), EMISOR, MCP_URL)

    assert datos["email"] == "usuario@mtechsol.com"
    assert datos["idp"] == "google"
    assert datos["sub"] == "110000000000000001"
    assert datos["exp"] - datos["iat"] == 3600
    assert datos["refresh_idp"] == REFRESH_GOOGLE


def test_access_token_vencido_o_de_otra_audiencia_no_se_lee(s, reloj):
    token = _access(s)

    with pytest.raises(sellos.SelloInvalido):
        s.leer_access(token, EMISOR, "https://otro.recurso.test/mcp")
    with pytest.raises(sellos.SelloInvalido):
        s.leer_access(token, "https://otro.emisor.test", MCP_URL)
    with pytest.raises(sellos.SelloInvalido):
        sellos.Sellos("otra-clave").leer_access(token, EMISOR, MCP_URL)
    reloj.avanzar(3599)
    assert s.leer_access(token, EMISOR, MCP_URL)["sub"] == "110000000000000001"
    reloj.avanzar(1)
    with pytest.raises(sellos.SelloInvalido):
        s.leer_access(token, EMISOR, MCP_URL)
