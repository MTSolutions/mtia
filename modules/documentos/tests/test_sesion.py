"""La sesión por omisión: hasta que llegue el inicio de sesión, rechaza todo Bearer."""
import pytest

from modules.documentos import sesion


@pytest.mark.parametrize("bearer", [
    "cualquier-cosa",
    "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiIxIn0.firma",
    "",
])
def test_la_sesion_por_omision_rechaza_todo_bearer(bearer):
    with pytest.raises(sesion.SesionInvalida):
        sesion.credencial(bearer)
