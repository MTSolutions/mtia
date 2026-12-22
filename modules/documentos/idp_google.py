"""Google, el proveedor de identidad del conector. Es el único módulo que lo nombra.

Sabe a qué URL mandar al usuario, cómo canjear el código, cómo renovar con el
refresh token de Google y cómo verificar el ID token. El ID token tiene la
audiencia del cliente de Google de mttools, la que docs-api acepta.
"""
from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlencode

import httpx
import jwt

from modules.documentos import sellos
from modules.documentos.config import Config

TIMEOUT = 10.0
EMISORES = ("accounts.google.com", "https://accounts.google.com")


class IdpRechazo(Exception):
    """Google rechazó: respondió un 4xx o entregó un ID token que no pasa la verificación."""


class IdpNoResponde(Exception):
    """Google no respondió: falla de red, timeout o un 5xx."""


@dataclass(frozen=True)
class Identidad:
    email: str
    sub: str
    refresh_token: str
    id_token: str
    vence: float  # el `exp` del ID token


class Google:
    nombre = "google"  # el `idp` de los tokens propios

    def __init__(self, config: Config):
        self.config = config
        self.redirect_uri = config.emisor + "/google/callback"
        self._claves = jwt.PyJWKClient(config.google_jwks_url, cache_keys=True, timeout=TIMEOUT)

    def url_de_login(self, state: str) -> str:
        # Sin `access_type=offline` y `prompt=consent`, Google no entrega refresh
        # token a un usuario que ya autorizó la aplicación.
        return self.config.google_auth_url + "?" + urlencode({
            "client_id": self.config.google_client_id, "response_type": "code",
            "scope": "openid email", "access_type": "offline", "prompt": "consent",
            "redirect_uri": self.redirect_uri, "state": state})

    def canjear(self, code: str) -> Identidad:
        respuesta = self._token(grant_type="authorization_code", code=code,
                                redirect_uri=self.redirect_uri)
        if not respuesta.get("refresh_token"):
            raise IdpRechazo("Google no entregó refresh token")
        return self._identidad(respuesta, respuesta["refresh_token"])

    def renovar(self, refresh_token: str) -> Identidad:
        respuesta = self._token(grant_type="refresh_token", refresh_token=refresh_token)
        return self._identidad(respuesta, refresh_token)

    def _token(self, **form) -> dict:
        try:
            r = httpx.post(self.config.google_token_url, timeout=TIMEOUT, data=dict(
                form, client_id=self.config.google_client_id,
                client_secret=self.config.google_client_secret))
        except httpx.HTTPError:
            raise IdpNoResponde("el endpoint de token de Google no respondió") from None
        if r.status_code >= 500:
            raise IdpNoResponde("el endpoint de token de Google respondió %d" % r.status_code)
        if r.status_code != 200:
            raise IdpRechazo("el endpoint de token de Google respondió %d" % r.status_code)
        try:
            return r.json()
        except ValueError:
            raise IdpNoResponde("el endpoint de token de Google no respondió JSON") from None

    def _identidad(self, respuesta: dict, refresh_token: str) -> Identidad:
        id_token = respuesta.get("id_token")
        if not isinstance(id_token, str):
            raise IdpRechazo("Google no entregó ID token")
        try:
            clave = self._claves.get_signing_key_from_jwt(id_token)
        except jwt.PyJWKClientConnectionError:
            raise IdpNoResponde("las claves de Google no se pudieron descargar") from None
        except (jwt.PyJWKClientError, jwt.InvalidTokenError):
            raise IdpRechazo("el ID token no es de una clave de Google") from None
        try:
            # El vencimiento se compara con `sellos.ahora()`, no con el reloj de PyJWT.
            datos = jwt.decode(id_token, clave, algorithms=["RS256"],
                               audience=self.config.google_client_id, issuer=EMISORES,
                               options={"verify_exp": False, "verify_iat": False,
                                        "require": ["iss", "aud", "sub", "exp"]})
        except jwt.InvalidTokenError:
            raise IdpRechazo("el ID token no pasa la verificación") from None
        if sellos.ahora() >= datos["exp"]:
            raise IdpRechazo("el ID token venció")
        if not datos.get("email") or datos.get("email_verified") is not True:
            raise IdpRechazo("el ID token no trae un email verificado")
        return Identidad(email=datos["email"], sub=datos["sub"], refresh_token=refresh_token,
                         id_token=id_token, vence=datos["exp"])
