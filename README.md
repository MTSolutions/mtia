# MTIA - Servicio ML/AI

Servicio central para tareas de ML/AI. Cada funcionalidad vive en su propio módulo dentro de `modules/`.

## Estructura

```
mtia/
├── api.py                          # Orquestador FastAPI (incluye routers de módulos)
├── modules/
│   └── stopreason/
│       ├── pipeline.py             # Pipeline ML (extract, train, predict CLI)
│       ├── router.py               # Endpoints FastAPI (POST /predict, GET /health)
│       ├── models/cic/             # Artefactos del modelo entrenado
│       └── data/                   # Datos de entrenamiento extraídos
│   └── documentos/                 # Conector MCP del portal Documentos (POST /documentos/mcp)
├── Dockerfile
└── pyproject.toml
```

## Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/health` | Chequeo de salud del servicio |
| GET | `/stopreason/health` | Salud del módulo stop-reason |
| POST | `/stopreason/predict` | Predecir top-k razones de detención |
| POST | `/documentos/mcp` | Servidor MCP del conector Documentos (ver «Módulo Documentos — conector MCP») |

### Request de predicción

```json
POST /stopreason/predict
{
  "dev_id": 1079,
  "duration": 60.0,
  "top_k": 3,
  "user_id": null,
  "timestamp": "2026-01-29T14:52:27"
}
```

## CLI (pipeline stopreason)

Cuando una máquina se detiene en la línea de producción, el sistema predice la razón de detención más probable usando un clasificador LightGBM entrenado con datos históricos de detenciones. El pipeline tiene tres pasos: **extract** → **train** → **predict**.

### Extract

Extrae eventos históricos de detención desde PostgreSQL (`j_s_reg`, `j_device`, `j_cod_state`, `j_line`) y construye un vector de features por cada evento de detención:

- **Temporales:** hora, día de la semana, mes
- **Contexto del dispositivo:** ID del dispositivo, operador, duración de la detención
- **Historial:** 2 razones de detención anteriores, tiempo desde la última detención
- **Topología de línea:** posición en la línea, largo de la línea, y estado de 4 vecinos (2 aguas arriba, 2 aguas abajo) en una ventana de 5 minutos

Las razones de detención con menos de `--min-samples` ocurrencias (por defecto 10) se filtran. Genera un archivo Parquet.

```bash
docker compose exec mtia stopreason extract --client-id 31 --output /app/modules/stopreason/data/cic.parquet --verbose
```

### Train

Entrena un clasificador LightGBM multi-clase. Compara dos modelos: solo-dispositivo (9 features) vs dispositivo+línea (25 features con contexto de vecinos), y persiste el modelo dispositivo+línea (mejor accuracy top-3).

Artefactos guardados: `model.joblib`, `label_encoder.joblib`, `metadata.json`.

Resultados CIC: ~85% top-1, ~95% top-3, ~97% top-5 (69 clases).

```bash
docker compose exec mtia stopreason train --data /app/modules/stopreason/data/cic.parquet --output /app/modules/stopreason/models/cic --verbose
```

### Predict

Consulta la base de datos en tiempo real para obtener contexto (info del dispositivo, detenciones recientes, estado de vecinos), arma el mismo vector de 25 features usado durante el entrenamiento, y retorna las top-k predicciones con scores de confianza y descripciones de razones de detención.

Disponible como comando CLI y como endpoint `POST /stopreason/predict`.

```bash
docker compose exec mtia stopreason predict --model-dir /app/modules/stopreason/models/cic --dev-id 1079 --verbose
```

## Agregar un nuevo módulo

1. Crear `modules/newmodule/` con `__init__.py`, `pipeline.py`, `router.py`
2. En `api.py`, agregar: `from modules.newmodule import router` + `app.include_router(router)`
3. Agregar `"modules.newmodule"` a `packages` en `pyproject.toml`

---

## Módulo RAG — Documentos por paso de proceso

RAG local que responde preguntas de operadores sobre los manuales de un paso
productivo en mtworkflows. Todo corre local: Ollama nativo macOS (GPU Metal)
+ Qdrant + mtia + pestaña "Documentos" en el frontend.

### Arquitectura

```
mtworkflows (Vue) ──JWT── mtia (FastAPI) ──┬── Ollama (host, Metal)  ← embeddings + LLM
                                           └── Qdrant (docker)       ← vectores por cliente
```

Modelos por defecto (MacBook Pro M4 24GB):

| Rol         | Modelo            | Memoria aprox. |
|-------------|-------------------|----------------|
| LLM         | `gemma4:e4b`      | ~8 GB          |
| Embeddings  | `bge-m3` (1024d)  | ~1 GB          |

Alternativas: `gemma4:e2b` (más rápido, menos calidad), `gemma4:26b` MoE
(más calidad, justo en memoria).

### Configuración inicial (una sola vez)

1. **Instalar Ollama nativo** — https://ollama.com/download/mac
   Ollama corre como servicio launchd en `localhost:11434`.

2. **Descargar modelos** (desde el host, no desde el contenedor):
   ```bash
   invoke mtia.pull-models
   # o manualmente: ollama pull gemma4:e4b bge-m3
   ```

3. **Levantar el stack RAG** (Qdrant + mtia con las nuevas variables):
   ```bash
   invoke mtia.up
   ```

4. **Verificar salud**:
   ```bash
   invoke mtia.health
   # Debe mostrar OK en mtia, qdrant, ollama, y los dos modelos descargados.
   ```

### Ingestar un manual

```bash
invoke mtia.ingest --client cyt --blueprint empaque \
    --path /ruta/a/manual-empaque.pdf
```

Esto copia el PDF a `mtia/documents/cyt/empaque/` (gitignored) y lo indexa.
Re-ingestar el mismo PDF reemplaza los fragmentos anteriores (idempotente).

Para reindexar todo un cliente (borra la colección en Qdrant y reingesta
desde disco):

```bash
invoke mtia.reindex --client cyt
```

### Endpoints HTTP

Todos requieren `Authorization: JWT <token>` con el mismo token que emite
el servicio `api` (pyramid_jwt, HS512, `JWT_SECRET` compartido vía `.env`).
El claim `client` del token debe coincidir con el parámetro `client`.

| Método | Ruta                                                | Uso                        |
|--------|-----------------------------------------------------|----------------------------|
| GET    | `/rag/documents?client=&blueprint_code=`            | Listar docs de un paso     |
| POST   | `/rag/ingest` (multipart: client, blueprint_code, file) | Subir e indexar       |
| DELETE | `/rag/documents?client=&blueprint_code=&source=`    | Borrar doc + vectores      |
| POST   | `/rag/chat?client=&blueprint_code=&question=&top_k=` | **SSE** stream de respuesta |

El stream de `/rag/chat` emite tres tipos de eventos:

- `citations` — lista `[{source, page, chunk_idx, score}]`, una sola vez al inicio.
- `token` — `{text: "..."}` por cada chunk del LLM.
- `done` — `{}` al final.

### Frontend — pestaña "Documentos"

En `mtworkflows`, la pestaña se agrega automáticamente al abrir una orden. El
`blueprint_code` se deriva del nombre del paso con `slugify()`
(`composables/useRag.js`): "Control de calidad" → `control_de_calidad`.

El proxy Vite `/mtia/*` → `http://mtia:8008` evita problemas de CORS.

### Umbral de rechazo

Si ningún fragmento supera `MIN_RETRIEVAL_SCORE` (0.30 por defecto, similitud
coseno en `bge-m3`), el endpoint emite:

> "No encontré información relevante en los documentos."

En lugar de llamar al LLM y arriesgar alucinaciones. Ajustar en
`modules/rag/router.py` si se valida contra un corpus real.

### Layout en disco

```
mtia/documents/<client>/<blueprint_code>/<archivo>.pdf
```

El árbol completo está en `.gitignore` — los documentos contienen IP del cliente.

### Tests

```bash
docker compose exec mtia python -m pytest modules/rag/tests/
```

Los tests de `test_ollama.py` se saltean automáticamente si Ollama no está
corriendo en el host. Los demás usan Qdrant real y Ollama stub.

### Problemas frecuentes

| Síntoma                                              | Causa / solución                                                 |
|------------------------------------------------------|------------------------------------------------------------------|
| `invoke mtia.health` → `FAIL ollama`                 | Ollama no está corriendo en el host. `brew services start ollama` |
| `ollama CLI missing`                                 | Falta instalar Ollama nativo (no corre en Docker — se pierde Metal) |
| `401 Unauthorized` en `/rag/*`                       | Header `Authorization: JWT <token>` ausente o `JWT_SECRET` distinto entre api y mtia |
| `403 Forbidden`                                      | El `client` pedido no coincide con el claim `client` del JWT     |
| Respuesta dice "No encontré información relevante"   | Normal si el corpus no cubre la pregunta. Ajustar threshold o agregar docs |
| `gemma4:e4b` no responde bien en español técnico     | Probar `gemma4:26b` (ver tabla de modelos arriba) y reindexar no es necesario |
| Embeddings muy lentos                                | Primera llamada a Ollama carga el modelo (cold start, ~5-10s). Tirar un `ollama run bge-m3` para pre-cargar |

---

## Módulo Plant Agent — Indicadores de planta por lenguaje natural

Asistente conversacional que responde preguntas sobre los indicadores
**oficiales** de una planta (OEE, disponibilidad, desempeño, calidad,
detenciones, producción) en español. La clave: **el agente es la interfaz;
mtapi2 es la fuente de verdad**. El LLM nunca calcula ni inventa cifras —
elige qué función de mtapi2 llamar, con qué argumentos, y narra el resultado.

### Arquitectura

```
frontend ──JWT── mtia (FastAPI) ──┬── LLM (Ollama/vLLM, in-environment)  ← elige herramienta
   modules/plantagent             └── mtapi2 (XMLRPC :7777)              ← indicadores oficiales
                                              └── webservice ORM → postgresdb
```

- **Tool-calling**, no text-to-SQL: cada herramienta envuelve una función de
  mtapi2, valida los argumentos contra el alcance del request y ejecuta. Las
  comparaciones ("¿qué equipo afecta más el OEE?") se calculan en código a
  partir de cifras oficiales, no por el modelo.
- **Por nombre y por nodo**: el agente trabaja con **nombres** (no ids) y acepta
  un `node` que puede ser **equipo, línea, sección o planta**. Resuelve el árbol
  con nombres vía `mtapi2.devtree_named`; para un nodo agregado pasa la **lista
  de dev_ids** a la función de indicador (que ya agrega listas internamente).
- **Aislamiento**: el claim `client` del JWT se exige (igual que en `rag`), el
  `plant_id` se valida contra `getplants`, y `device_meta`/`device_names`
  filtran por cliente (ids ajenos se descartan).
- **mtia no necesita GPU**: solo orquesta. El motor de inferencia (Ollama/vLLM)
  es lo único que usa GPU; mtia lo alcanza por `OLLAMA_URL`/`LLM_URL`.

### Endpoints

Requieren `Authorization: JWT <token>` (mismo token que emite `api`).

| Método | Ruta                                              | Uso                        |
|--------|---------------------------------------------------|----------------------------|
| GET    | `/plantagent/health`                              | salud del módulo           |
| POST   | `/plantagent/chat?client=&plant_id=&question=`    | **SSE** stream de respuesta |

`conversation_id` (opcional, elegido por el cliente, p. ej. un UUID) activa la
memoria de conversación: los intercambios previos bajo el mismo id se reinyectan
al contexto, así las preguntas de seguimiento ("¿y ayer?") se resuelven solas.
Memoria genérica en proceso (`modules/memory.py`), aislada por identidad del
JWT (cliente + login). Las conversaciones se conservan completas; los límites
son solo de seguridad: presupuesto de reinyección en caracteres
(`MTIA_MEMORY_MAX_CHARS`, default 24000 ≈ 6k tokens — en hilos largos los
turnos más viejos salen del contexto reinyectado, no de la conversación),
TTL de inactividad (`MTIA_MEMORY_TTL_S`, default 86400 = 24 h) y tope global
de conversaciones (`MTIA_MEMORY_MAX_CONVERSATIONS`, default 1000). Sin el
parámetro, cada request es sin estado. La TUI interactiva genera un id por
sesión automáticamente.

Eventos SSE: `tool` (`{name, args, period}` — un evento por llamada a mtapi2,
traza de auditoría de cada cifra), `token` (`{text}`), `done` (`{}`), `error`
(`{message}`). Códigos: `401` sin/JWT inválido, `403` `client` no coincide,
`404` `plant_id` ajeno al cliente, `503` mtapi2 no disponible.

Log del servidor: por cada consulta, el log de la app (nivel INFO) registra
quién preguntó (el `login` del JWT) y el largo de la pregunta (`q_len`), nunca
su texto; por cada herramienta, una línea `plantagent tool <herramienta>` con el
`login` y la duración, también si termina en error. El access log de uvicorn
escribe la ruta sin su query, así que no guarda las preguntas
(`/plantagent/chat`, `/rag/chat`) ni el `code` y el `state` del callback de
Google.

### Catálogo de herramientas

El agente trabaja **por nombre** y casi todas las herramientas aceptan un
**`node`** (equipo, línea, sección o planta) y un **`period`** relativo. Para un
nodo agregado, la familia OEE pasa la lista de dev_ids al indicador (que agrega
internamente); `production` suma; `top_stops`/`rank_downtime`/`stops_detail`/
`sabana` usan el conjunto de equipos del nodo. Cada llamada emite un evento SSE
`tool` (traza de auditoría de la cifra).

| Herramienta | Parámetros | Qué responde / ejemplo |
|---|---|---|
| `oee` · `disponibilidad` · `rendimiento` · `calidad` · `cumplimiento` | `node`, `period` | el indicador del nodo (0–1). *"¿OEE de la Línea 2 esta semana?"* |
| `rank_devices` | `indicator`, `order`, `period` | equipos por un indicador, peor o mejor primero. *"¿qué equipo afecta más el OEE?"* (oee/worst) · *"¿la máquina con más disponibilidad?"* (disponibilidad/best) |
| `rank_downtime` | `node?`, `period` | equipos por tiempo total detenido, mayor primero. *"¿qué máquina estuvo más detenida ayer?"* |
| `top_stops` | `period`, `by`=`time`\|`count`, `node?` | motivos de detención agregados (tiempo o conteo). *"¿la detención más repetida/larga?"* |
| `stops_detail` | `node?`, `period`, `reason?` | lista cronológica de paradas con hora inicio/fin, duración y motivo. *"¿a qué hora fueron las detenciones programadas?"* |
| `production` | `node`, `period`, `measure` | producción del nodo (suma). *"¿cuánto produjo la Envasadora ayer?"* |
| `daily_oee` | `node`, `period` | OEE por día + mejor/peor día. *"¿el mejor día de la semana pasada?"* |
| `sabana` | `node?`, `period` | detalle de corridas: totales, producción por producto y muestra de filas. *"¿producción por producto de la Termoformadora 9 ayer?"* |

- **`period`**: `hoy`, `ayer`, `anteayer`, `esta semana`, `semana pasada`,
  `este mes`, `mes pasado`, `últimos N días`, o un mes por nombre (`mayo`,
  `el mes de diciembre`).
- **`indicator` / `order`** (rank_devices): indicador a clasificar
  (oee/disponibilidad/rendimiento/calidad/cumplimiento) y `worst` (más bajo
  primero) o `best` (más alto primero).
- **`measure`** (production): `standard` = contador × kp (default), `counter` =
  contador crudo, `tons` = toneladas.
- **`by`** (top_stops): `time` (detención más larga) o `count` (más repetida).
- **`reason`** (stops_detail): substring del motivo, p.ej. `PROGRAMADO`, `AVERIA`.

Notas:
- Tres herramientas de detención, distintas: `top_stops` (motivos agregados) ·
  `rank_downtime` (equipos por tiempo detenido) · `stops_detail` (cada parada
  con su horario).
- **Fuente de datos**: `top_stops`/`rank_downtime`/`stops_detail` leen `S_reg`
  (vía `pareto`/`stop_intervals`) y sirven para **cualquier cliente**; `sabana`
  requiere SabanaRows precalculados (clientes con el DAG sabana).
- `cumplimiento` es específico por cliente; si no está, responde "no disponible"
  en vez de fallar.
- `kp` es un **multiplicador de la especificación del producto**, no una unidad;
  la unidad de medida vive en `Device.unit` (la expone `mtapi2.device_meta`).
- Resolución por nombre/aislamiento: el árbol con nombres viene de
  `mtapi2.devtree_named`; `device_meta`/`device_names` filtran por cliente.

### Variables de entorno

| Var | Uso |
|---|---|
| `LLM_PROVIDER` | backend del chat-LLM: `ollama` (default, in-environment) u `openrouter`/cualquier servidor OpenAI-compatible |
| `OLLAMA_URL` / `LLM_MODEL` | endpoint Ollama y modelo del LLM (compartido con RAG) |
| `LLM_URL` | base URL OpenAI-compatible cuando `LLM_PROVIDER≠ollama` (default `https://openrouter.ai/api/v1`; sirve para vLLM/llama.cpp: `http://vllm:8000/v1`) |
| `OPENROUTER_API_KEY` (o `LLM_API_KEY`) | Bearer key del backend OpenAI-compatible |
| `MTAPI2_URL` | XMLRPC de mtapi2 (default `http://mtapi2:7777/api/xmlrpc`) |
| `JWT_SECRET` | mismo secreto que `api` (HS512) |
| `PLANTAGENT_DEFAULT_TZ` | tz de la planta para resolver "hoy/ayer/…" (default `America/Santiago`; resolver por planta es un pendiente) |

> **OpenRouter = egreso externo.** El default sigue siendo inferencia
> in-environment. Activar `LLM_PROVIDER=openrouter` envía la pregunta, los
> esquemas de herramientas y los **resultados agregados** de mtapi2 (nunca filas
> crudas) a un servicio externo — usarlo solo para bake-offs de modelos o como
> fallback acordado con el cliente. Los embeddings del RAG siempre quedan en
> `OLLAMA_URL` (local).

### Modelo: dev vs producción

- **Modelo objetivo: `gemma4:12b`.** Hace tool-calling fiable y resuelve bien
  nodos y períodos relativos. Requiere **Ollama ≥ 0.30.4** (el soporte de la
  12B unificada se agregó en 0.30.3 pero el manifest exige 0.30.4; usar el
  estable cuando salga, o el pre-release `v0.30.4-rcN`). `gemma4:e4b` sirve para
  *plumbing* pero su tool-calling es débil.
- **Apuntar mtia al modelo**: `LLM_MODEL=gemma4:12b` (ver Variables de entorno).
- **Producción (in-environment)**: nodo GPU propio (Linode/on-prem) con
  `gemma4:12b` vía Ollama o vLLM. El backend LLM se selecciona por env
  (`LLM_PROVIDER`/`OLLAMA_URL`/`LLM_URL`/`LLM_MODEL`), así que dev → GPU →
  OpenRouter no cambian el código de mtia.
- **OpenRouter (opt-in)**: `LLM_PROVIDER=openrouter`,
  `OPENROUTER_API_KEY=sk-or-…`, `LLM_MODEL=<modelo OpenRouter>` (p. ej.
  `google/gemma-3-27b-it`). Mismo agente, mismas herramientas; el adaptador
  OpenAI traduce mensajes/tool-calls en ambas direcciones. Ver la nota de
  egreso externo arriba.

### Ejemplos

La forma más simple de probar es la CLI/TUI (dentro del contenedor; firma un
JWT desde `JWT_SECRET`):

```bash
# interactivo
docker compose exec -it mtia python -m modules.plantagent.tui \
    --client <cliente> --plant-id <id>

# una sola pregunta
docker compose exec -T mtia python -m modules.plantagent.tui \
    --client <cliente> --plant-id <id> \
    --question "¿qué máquina estuvo más tiempo detenida ayer?"
```

Preguntas que cubre (por nombre, cualquier nodo, períodos relativos):
- *¿qué equipo afecta más el OEE esta semana?* → `rank_oee`
- *¿qué máquina estuvo más tiempo detenida ayer?* → `rank_downtime`
- *¿OEE de la sección Químicos el mes pasado?* → `oee` (agrega la sección)
- *¿cuál fue el mejor día de la semana pasada para la Máquina de tostadores?* → `daily_oee`

Vía HTTP directo (SSE): `POST /plantagent/chat?client=&plant_id=&question=`
con `Authorization: JWT <token>`; agrega `&conversation_id=<uuid>` para
mantener la conversación entre requests.

### Tests

```bash
docker compose exec mtia python -m pytest modules/plantagent/tests/
```

Los tests stubean **mtapi2 y el LLM** (sin red): periodos, scope, catálogo de
herramientas, loop de tool-calling, auth y forma del SSE.

### Problemas frecuentes

| Síntoma | Causa / solución |
|---|---|
| `ollama pull gemma4:12b` → `412 requires a newer version` | El manifest de la 12B exige Ollama ≥ 0.30.4. Actualizar a 0.30.4 estable (`brew upgrade --cask ollama-app`) o correr el pre-release `v0.30.4-rcN` (binario del `.tgz` de GitHub). |
| `llama-server binary not found` en macOS | La **fórmula** de Homebrew `ollama` viene incompleta. Usar la **app oficial** (`brew install --cask ollama-app` o ollama.com), no la fórmula. |
| `503` en `/plantagent/chat` | mtapi2 no responde. Verificar el contenedor `mtapi2`. |
| "no encontré '<nombre>'" | El nodo no existe o el nombre no coincide; el error lista los disponibles. Probá con el nombre exacto del equipo/línea/sección. |
| Respuestas con tool-calling poco fiables | `gemma4:e4b` es débil; usar `gemma4:12b` (`LLM_MODEL=gemma4:12b`, Ollama ≥ 0.30.4). |


## Módulo Documentos — conector MCP

Servidor MCP remoto para un conector de claude.ai. Pide a docs-api, el backend
del portal Documentos, la URL de subida de un solo uso en nombre del usuario
del chat, y consulta si un documento ya existe. Así el skill que arma el zip de
un documento en claude.ai lo puede subir sin tener la sesión de Google del
usuario.

### Endpoint

`POST /documentos/mcp`: transporte streamable HTTP, sin sesiones MCP y con
respuestas JSON. Todo pedido, también `initialize` y `tools/list`, pasa antes
por la sesión del conector (`modules/documentos/sesion.py`), que cambia el
access token que manda Claude por el ID token de Google del usuario. Sin Bearer,
con otro esquema o con un access token que no vale, la respuesta es `401` con
`WWW-Authenticate: Bearer resource_metadata="…"`: la URL de los metadatos con
que Claude inicia sesión. A docs-api solo va el ID token, nunca el token de Claude.

### Inicio de sesión

El servidor MCP es su propio authorization server OAuth 2.1 (`oauth.py`) y
delega el login en Google (`idp_google.py`), con el cliente de Google de
mttools: así el ID token tiene la audiencia que docs-api ya acepta. Con
`DOCUMENTOS_MCP_URL` = U y B = U sin su último segmento (`…/documentos`):

| Qué | URL pública |
|---|---|
| Metadatos del recurso (RFC 9728) | origen de U + `/.well-known/oauth-protected-resource` + ruta de U |
| Metadatos del authorization server (RFC 8414) | origen de B + `/.well-known/oauth-authorization-server` + ruta de B |
| Autorización, con la pantalla de consentimiento | B + `/authorize` |
| Token (`authorization_code` con PKCE S256, y `refresh_token`) | B + `/token` |
| Callback de Google | B + `/google/callback` |

Con U = `https://mtia.ejemplo.cl/documentos/mcp`, los metadatos quedan en
`https://mtia.ejemplo.cl/.well-known/oauth-protected-resource/documentos/mcp` y
`https://mtia.ejemplo.cl/.well-known/oauth-authorization-server/documentos`. Si
mtia se publica detrás de un proxy, esas dos rutas tienen que llegar sin reescribir.

**En el panel de claude.ai** se escribe solo la URL del servidor MCP (U). Claude
se identifica con su documento de metadatos de cliente (CIMD): no hay client id
ni client secret que copiar.

**En el cliente de Google de mttools de cada entorno**, B + `/google/callback`
tiene que estar entre los URI de redirección autorizados. Sin eso Google
rechaza el login.

**Los tokens.** El access token vive una hora; Claude lo renueva con el refresh
token sin pasar por Google de nuevo. Cada renovación entrega un refresh token
nuevo, y cada refresh token vence a los 30 días de emitido: **la sesión vence
después de 30 días sin usar el conector**, y entonces Claude pide el login de
nuevo. No hay almacén de sesiones: el refresh token de Google viaja cifrado
dentro de los tokens que recibe Claude, y en memoria quedan solo los códigos
y los `state` ya usados y el ID token vigente de cada usuario. Por eso un
refresh token ya rotado sigue valiendo hasta su plazo. Basta un solo proceso de mtia
(`uvicorn api:app`, sin `--workers`).

**Cuando Google revoca el acceso** (el usuario quita la aplicación de su cuenta
de Google, o la cuenta se suspende), la renovación siguiente falla: la llamada a
la herramienta responde `401` y Claude pide el login de nuevo. Puede tardar
hasta una hora, lo que dura un ID token ya guardado. Si Google no responde,
`/token` responde `503` y la sesión sigue sirviendo cuando Google vuelve.

### Variables de entorno

Las cinco primeras son obligatorias. Sin una de ellas, o con una vacía, el
módulo no se monta: `/documentos/mcp` y los endpoints del inicio de sesión
responden `404` y el log trae un error que nombra la variable; el resto de mtia
arranca igual.

| Var | Uso |
|---|---|
| `DOCS_API_URL` | URL base de docs-api, sin barra final (`http://docs-api:8210` en un workspace) |
| `DOCUMENTOS_MCP_URL` | U, la URL pública del servidor MCP, sin barra final; termina en `/documentos/mcp` |
| `DOCS_GOOGLE_CLIENT_ID` | El client id de Google de mttools, el mismo que usa docs-api |
| `DOCS_GOOGLE_CLIENT_SECRET` | El client secret de ese cliente de Google |
| `DOCUMENTOS_CLAVE_SELLADO` | La clave del servidor, de 32 bytes o más (más corta, el módulo no se monta): de ella salen, con HKDF-SHA256, la de cifrado y la de firma de los tokens. Cambiarla cierra todas las sesiones. Se genera con `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `DOCUMENTOS_CLAUDE_CLIENT_ID` | El único `client_id` que se acepta. Por omisión, `https://claude.ai/oauth/mcp-oauth-client-metadata` |
| `DOCUMENTOS_CLAUDE_REDIRECT_URI` | El único `redirect_uri` que se acepta. Por omisión, `https://claude.ai/api/mcp/auth_callback` |
| `DOCUMENTOS_GOOGLE_AUTH_URL`, `DOCUMENTOS_GOOGLE_TOKEN_URL`, `DOCUMENTOS_GOOGLE_JWKS_URL` | Los endpoints de Google: autorización, token y claves. Por omisión, los de Google. Existen para conectar un doble en las pruebas; en un servidor no se definen |

### Herramientas

| Herramienta | Entrada | Resultado |
|---|---|---|
| `crear_subida` | `slug`; `base` opcional (sin ella docs-api usa su colección por omisión) | `url`, `expires_at`, `coleccion` y `stem` que respondió `POST /docs/subidas` |
| `consultar_documento` | `slug` y `base` | `existe`, `coleccion`, `stem`, `ultima_version` y `url` (del portal), con `GET /docs/{base}/{slug}`. Si no existe: `existe` en `false` y lo demás en `null`, sin error |

Un `401` o `403` de docs-api es el error «El usuario no puede subir documentos
al portal Documentos.». Otro código, o docs-api sin responder (timeout de 15 s),
es un error que dice que el portal rechazó el pedido o no respondió; con un
`400` de `crear_subida` incluye el `detail` de docs-api.

### Tests

```bash
docker compose exec -T -w /app mtia python -m pytest -q modules/documentos/tests/
```

Los tests hablan HTTP con la app, como Claude, y reemplazan docs-api
(`httpx.MockTransport`), Google (un servidor en `127.0.0.1` conectado por las
tres `DOCUMENTOS_GOOGLE_*_URL`) y el reloj (`sellos.ahora`): sin red. Los de las
herramientas reemplazan además la sesión (`sesion.credencial`).
