"""Filtros de log de mtia."""
from __future__ import annotations

import logging


class SinQuery(logging.Filter):
    """Quita la query de la ruta en el access log de uvicorn.

    En mtia la query trae preguntas de operadores (`/plantagent/chat`, `/rag/chat`)
    y parámetros de OAuth (`code` y `state` del callback de Google), así que se
    quita de toda ruta. uvicorn registra cada pedido con
    `'%s - "%s %s HTTP/%s" %d'`: la ruta con su query es `record.args[2]`.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == 5 and isinstance(args[2], str):
            record.args = (*args[:2], args[2].split("?", 1)[0], *args[3:])
        return True
