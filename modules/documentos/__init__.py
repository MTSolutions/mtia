"""Documentos — conector MCP de claude.ai para el portal Documentos.

Publica en `/documentos/mcp` las herramientas `crear_subida` y
`consultar_documento`, que llaman a docs-api con el ID token de Google del
usuario del chat (ver `sesion`).
"""
from modules.documentos.servidor import montar

__all__ = ["montar"]
