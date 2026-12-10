"""Los valores propios del authorization server del conector: sellos y access tokens.

Un sello es cifrado autenticado (Fernet): opaco para quien lo recibe y no abre
si se alteró o viene de otra clave. Cada sello dice de qué tipo es, y un tipo no
vale como otro. El access token es un JWT HS256 que lleva sellado el refresh
token del proveedor de identidad.

Las dos claves, la de cifrado y la de firma, se derivan de `DOCUMENTOS_CLAVE_SELLADO`
con HKDF-SHA256, cada una con su `info`.
Todo el módulo lee la hora con `ahora()`, que los tests reemplazan.
"""
from __future__ import annotations

import base64
import json
import time

import jwt
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

PEDIDO = "pedido"     # el pedido de Claude a /authorize, en la pantalla de consentimiento
ESTADO = "estado"     # el `state` que va al proveedor de identidad tras aceptar
CODIGO = "codigo"     # el código de autorización propio
REFRESH = "refresh"   # el refresh token que recibe Claude
GRT = "grt"           # el refresh token del proveedor, dentro del access token

VIDA_ACCESS = 3600


class SelloInvalido(Exception):
    """El valor no abre: alterado, de otra clave, de otro tipo o vencido."""


def ahora() -> float:
    return time.time()


def _derivar(clave: str, uso: str) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                info=("documentos/%s" % uso).encode()).derive(clave.encode())


class Sellos:
    def __init__(self, clave: str):
        self._fernet = Fernet(base64.urlsafe_b64encode(_derivar(clave, "sellado")))
        self._firma = _derivar(clave, "firma")

    def sellar(self, tipo: str, datos, vida: int | None = None) -> str:
        """`datos` es cualquier valor JSON. Con `vida`, el sello vence a esos segundos."""
        vence = None if vida is None else ahora() + vida
        contenido = json.dumps({"tipo": tipo, "datos": datos, "vence": vence})
        return self._fernet.encrypt(contenido.encode()).decode()

    def abrir(self, tipo: str, sello):
        """`sello` puede venir de un formulario: lo que no es texto no abre."""
        if not isinstance(sello, str):
            raise SelloInvalido("el sello no es texto")
        try:
            contenido = json.loads(self._fernet.decrypt(sello.encode()))
        except InvalidToken:
            raise SelloInvalido("el sello no abre") from None
        if contenido["tipo"] != tipo:
            raise SelloInvalido("el sello es de otro tipo")
        if contenido["vence"] is not None and ahora() >= contenido["vence"]:
            raise SelloInvalido("el sello venció")
        return contenido["datos"]

    def emitir_access(self, emisor: str, audiencia: str, *, sub: str, email: str, idp: str,
                      refresh_idp: str) -> str:
        """El access token: vive `VIDA_ACCESS` segundos y lleva sellado `refresh_idp`."""
        emitido = int(ahora())
        return jwt.encode({"iss": emisor, "aud": audiencia, "sub": sub, "email": email,
                           "idp": idp, "iat": emitido, "exp": emitido + VIDA_ACCESS,
                           "grt": self.sellar(GRT, refresh_idp)},
                          self._firma, algorithm="HS256")

    def leer_access(self, token: str, emisor: str, audiencia: str) -> dict:
        """Los datos del access token, con el refresh token del proveedor abierto en
        `refresh_idp`. Lanza `SelloInvalido` si la firma, `iss` o `aud` no calzan o
        si venció: vencido desde el segundo `exp` inclusive."""
        try:
            # El vencimiento se compara con `ahora()`, no con el reloj de PyJWT.
            datos = jwt.decode(token, self._firma, algorithms=["HS256"], audience=audiencia,
                               issuer=emisor, options={
                                   "verify_exp": False, "verify_iat": False,
                                   "require": ["iss", "aud", "sub", "exp", "grt"]})
        except jwt.InvalidTokenError:
            raise SelloInvalido("el access token no es válido") from None
        if ahora() >= datos["exp"]:
            raise SelloInvalido("el access token venció")
        datos["refresh_idp"] = self.abrir(GRT, datos.pop("grt"))
        return datos
