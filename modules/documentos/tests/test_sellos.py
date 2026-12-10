"""Los sellos y el access token, por la interfaz de `sellos`, sin HTTP."""
import base64
import io
import json

import jwt
import pytest
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from starlette.datastructures import UploadFile

from modules.documentos import sellos

from .conftest import CLAVE_SELLADO, EMAIL, EMISOR, MCP_URL, REFRESH_GOOGLE, SUB


@pytest.fixture
def s():
    return sellos.Sellos(CLAVE_SELLADO)


def _access(s):
    return s.emitir_access(EMISOR, MCP_URL, sub=SUB, email=EMAIL, idp="google",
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

    assert datos["email"] == EMAIL
    assert datos["idp"] == "google"
    assert datos["sub"] == SUB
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
    assert s.leer_access(token, EMISOR, MCP_URL)["sub"] == SUB
    reloj.avanzar(1)
    with pytest.raises(sellos.SelloInvalido):
        s.leer_access(token, EMISOR, MCP_URL)


def _hkdf(info):
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                info=info.encode()).derive(CLAVE_SELLADO.encode())


def test_las_claves_se_derivan_con_hkdf(s):
    fernet = Fernet(base64.urlsafe_b64encode(_hkdf("documentos/sellado")))
    contenido = json.loads(fernet.decrypt(s.sellar(sellos.CODIGO, {"a": 1}).encode()))
    datos = jwt.decode(_access(s), _hkdf("documentos/firma"), algorithms=["HS256"],
                       audience=MCP_URL, options={"verify_exp": False, "verify_iat": False})

    assert contenido["datos"] == {"a": 1}
    assert datos["sub"] == SUB


@pytest.mark.parametrize("sello", [None, b"bytes", UploadFile(io.BytesIO(b"x"), filename="x")])
def test_un_sello_que_no_es_texto_no_abre(s, sello):
    with pytest.raises(sellos.SelloInvalido):
        s.abrir(sellos.CODIGO, sello)
