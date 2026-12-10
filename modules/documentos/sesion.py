"""La sesión del conector: del access token que Claude manda al MCP al ID token de Google del usuario.

`credencial` valida el access token propio y devuelve un ID token vigente del
usuario: el que tiene guardado en memoria o uno fresco, que pide al proveedor de
identidad con el refresh token que viaja sellado dentro del access token. El
access token nunca sale hacia docs-api.

El servidor llama a `sesion.credencial` a través del módulo en cada pedido, así
que basta con asignar `modules.documentos.sesion.credencial` para cambiarla.
"""
from __future__ import annotations

import threading

from modules.documentos import sellos
from modules.documentos.config import Config
from modules.documentos.idp_google import Google, Identidad, IdpNoResponde, IdpRechazo

# Un ID token guardado se entrega solo si le queda más que esto de vigencia.
MARGEN = 60

_configuracion: tuple[Config, sellos.Sellos, Google] | None = None
# El ID token de cada usuario (`sub`), mientras siga vigente. En memoria: alcanza
# con un solo proceso de mtia.
_id_tokens: dict[str, Identidad] = {}
_candado = threading.Lock()


class SesionInvalida(Exception):
    """El Bearer no es válido o venció, o Google ya no entrega un ID token."""


def configurar(config: Config, sellador: sellos.Sellos, idp: Google) -> None:
    """La llama `montar`. Una configuración nueva empieza sin ID tokens guardados."""
    global _configuracion
    _configuracion = (config, sellador, idp)
    with _candado:
        _id_tokens.clear()


def credencial(bearer: str) -> str:
    """Devuelve el ID token de Google del usuario dueño de `bearer`, el que acepta
    `require_reader` de docs-api. Lanza `SesionInvalida` si no hay sesión, también
    cuando Google no responde: el 401 hace que Claude intente renovar."""
    if _configuracion is None:
        raise SesionInvalida("el inicio de sesión del conector no está configurado")
    config, sellador, _ = _configuracion
    try:
        datos = sellador.leer_access(bearer, config.emisor, config.mcp_url)
    except sellos.SelloInvalido:
        raise SesionInvalida("el access token no es válido o venció") from None
    with _candado:
        guardado = _id_tokens.get(datos["sub"])
    if guardado and guardado.vence - sellos.ahora() > MARGEN:
        return guardado.id_token
    try:
        return renovar(datos["sub"], datos["refresh_idp"]).id_token
    except (IdpRechazo, IdpNoResponde):
        raise SesionInvalida("el proveedor de identidad no entregó un ID token") from None


def renovar(sub: str, refresh_token: str) -> Identidad:
    """Pide al proveedor un ID token fresco y lo guarda. Si el proveedor rechaza,
    borra el ID token guardado del usuario y relanza `IdpRechazo`."""
    _, _, idp = _configuracion
    try:
        identidad = idp.renovar(refresh_token)
    except IdpRechazo:
        with _candado:
            _id_tokens.pop(sub, None)
        raise
    with _candado:
        ahora = sellos.ahora()
        for vencido in [k for k, guardada in _id_tokens.items() if guardada.vence <= ahora]:
            del _id_tokens[vencido]
        _id_tokens[sub] = identidad
    return identidad
