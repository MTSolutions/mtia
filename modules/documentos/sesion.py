"""La sesión del conector: del Bearer que Claude manda al MCP al ID token de Google del usuario.

La implementación real (el inicio de sesión del conector) llega en la issue
siguiente del proyecto. Hasta entonces `credencial` rechaza todo Bearer: el
módulo se puede desplegar y nadie lo puede usar.

El servidor llama a `sesion.credencial` a través del módulo en cada pedido, así
que basta con asignar `modules.documentos.sesion.credencial` para cambiarla.
"""


class SesionInvalida(Exception):
    """El Bearer no es válido o venció, o Google ya no entrega un ID token."""


def credencial(bearer: str) -> str:
    """Devuelve el ID token de Google del usuario dueño de `bearer`, el que acepta
    `require_reader` de docs-api. Lanza `SesionInvalida` si no hay sesión."""
    raise SesionInvalida("el inicio de sesión del conector todavía no existe")
