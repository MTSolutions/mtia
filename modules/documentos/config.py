"""La configuración del inicio de sesión del conector, leída del entorno.

U es `DOCUMENTOS_MCP_URL`, la URL pública del servidor MCP; B es U sin su último
segmento, el emisor (`issuer`) del authorization server. Las demás URL públicas
salen de esas dos.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

OBLIGATORIAS = ("DOCUMENTOS_MCP_URL", "DOCS_GOOGLE_CLIENT_ID", "DOCS_GOOGLE_CLIENT_SECRET",
                "DOCUMENTOS_CLAVE_SELLADO")

POR_OMISION = {
    # Del documento de metadatos de cliente (CIMD) que Claude publica en su `client_id`.
    "DOCUMENTOS_CLAUDE_CLIENT_ID": "https://claude.ai/oauth/mcp-oauth-client-metadata",
    "DOCUMENTOS_CLAUDE_REDIRECT_URI": "https://claude.ai/api/mcp/auth_callback",
    "DOCUMENTOS_GOOGLE_AUTH_URL": "https://accounts.google.com/o/oauth2/v2/auth",
    "DOCUMENTOS_GOOGLE_TOKEN_URL": "https://oauth2.googleapis.com/token",
    "DOCUMENTOS_GOOGLE_JWKS_URL": "https://www.googleapis.com/oauth2/v3/certs",
}


LARGO_MINIMO_CLAVE = 32  # bytes, en UTF-8


class FaltaVariable(Exception):
    """Una variable obligatoria falta o está vacía. Lleva su nombre, no su valor."""

    motivo = "no está definido en el entorno del contenedor mtia"

    def __init__(self, nombre: str):
        super().__init__(nombre)
        self.nombre = nombre


class ClaveCorta(FaltaVariable):
    """La clave de sellado mide menos de `LARGO_MINIMO_CLAVE` bytes: cuenta como ausente."""

    motivo = "mide menos de %d bytes" % LARGO_MINIMO_CLAVE


@dataclass(frozen=True)
class Config:
    mcp_url: str
    claude_client_id: str
    claude_redirect_uri: str
    google_client_id: str
    google_client_secret: str
    google_auth_url: str
    google_token_url: str
    google_jwks_url: str
    clave_sellado: str

    @property
    def emisor(self) -> str:
        """B: U sin su último segmento."""
        return self.mcp_url.rsplit("/", 1)[0]

    @property
    def url_metadatos_recurso(self) -> str:
        """RFC 9728: origen de U + `/.well-known/oauth-protected-resource` + ruta de U."""
        return _bien_conocida(self.mcp_url, "oauth-protected-resource")

    @property
    def url_metadatos_servidor(self) -> str:
        """RFC 8414: origen de B + `/.well-known/oauth-authorization-server` + ruta de B."""
        return _bien_conocida(self.emisor, "oauth-authorization-server")


def _bien_conocida(url: str, nombre: str) -> str:
    partes = urlsplit(url)
    return "%s://%s/.well-known/%s%s" % (partes.scheme, partes.netloc, nombre, partes.path)


def leer(entorno: Mapping[str, str]) -> Config:
    """Lanza `FaltaVariable` con la primera obligatoria que falta o está vacía, y
    `ClaveCorta` si la clave de sellado no alcanza el largo mínimo."""
    for nombre in OBLIGATORIAS:
        if not entorno.get(nombre):
            raise FaltaVariable(nombre)
    if len(entorno["DOCUMENTOS_CLAVE_SELLADO"].encode()) < LARGO_MINIMO_CLAVE:
        raise ClaveCorta("DOCUMENTOS_CLAVE_SELLADO")
    valor = {nombre: entorno.get(nombre) or por_omision
             for nombre, por_omision in POR_OMISION.items()}
    return Config(
        mcp_url=entorno["DOCUMENTOS_MCP_URL"].rstrip("/"),
        claude_client_id=valor["DOCUMENTOS_CLAUDE_CLIENT_ID"],
        claude_redirect_uri=valor["DOCUMENTOS_CLAUDE_REDIRECT_URI"],
        google_client_id=entorno["DOCS_GOOGLE_CLIENT_ID"],
        google_client_secret=entorno["DOCS_GOOGLE_CLIENT_SECRET"],
        google_auth_url=valor["DOCUMENTOS_GOOGLE_AUTH_URL"],
        google_token_url=valor["DOCUMENTOS_GOOGLE_TOKEN_URL"],
        google_jwks_url=valor["DOCUMENTOS_GOOGLE_JWKS_URL"],
        clave_sellado=entorno["DOCUMENTOS_CLAVE_SELLADO"],
    )
