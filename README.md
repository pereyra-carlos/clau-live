# clau-live

Lab para conversar **por voz, en vivo**, con un agente personal dentro de un voice chat de Telegram, usando **Gemini 3.1 Flash Live** (audio↔audio nativo, voz Aoede).

> Post largo con todos los detalles, gotchas y arquitectura: **[pereyra.ar/blog/clau-live](https://pereyra.ar/blog/clau-live/)**

## Qué hay acá

Tres PoCs en arco progresivo, más una integración de tools como bonus:

| PoC | Qué prueba | Cómo correr |
|---|---|---|
| **`poc1_local/`** | Mic ↔ Gemini Live, conversación interrumpible local. Solo notebook + auriculares. | `python poc1_local/mic_live.py --gain 2.0 --debug` |
| **`poc2_tgcalls/`** | Userbot Hydrogram + py-tgcalls metiendo audio en un voice chat de Telegram. Incluye 7 tools read-only de infra (GPU + K3s) en `infra_tools.py`. | `python poc2_tgcalls/bridge.py --debug` |
| **`poc3_video/`** | PoC 2 + frames de video del celu (cámara o screen sharing) → Gemini multimodal. clau describe lo que ve. | `python poc3_video/bridge_video.py --debug` |

## Setup

### 1. Cuenta y credenciales

```bash
cp .env.example .env
# editar .env y completar:
#   GOOGLE_API_KEY      (de AI Studio: https://aistudio.google.com/apikey)
#   TELEGRAM_API_ID     (de https://my.telegram.org/auth?to=apps)
#   TELEGRAM_API_HASH   (idem)
#   TELEGRAM_PHONE      (cuenta de USUARIO, NO bot — los bots no pueden entrar a voice chats)
```

### 2. Entorno Python

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt          # PoC 1
.venv/bin/pip install -r requirements-poc2.txt     # PoC 2/3 (compila py-tgcalls, ~2 min)
.venv/bin/pip install -r poc3_video/requirements.txt  # solo Pillow extra
```

### 3. PoC 1 (local)

Solo necesita Python 3.10+, `libportaudio2`, y un par de auriculares cerrados.

```bash
sudo apt install libportaudio2
.venv/bin/python poc1_local/file_to_live.py fixtures/01_saludo.wav  # WAV → respuesta
.venv/bin/python poc1_local/mic_live.py --gain 2.0                  # mic real-time
```

### 4. PoC 2 / 3 (Telegram)

Requiere una cuenta de Telegram dedicada y un grupo donde ella esté como participante.

```bash
.venv/bin/python poc2_tgcalls/login.py    # interactivo, pide código SMS
.venv/bin/python poc2_tgcalls/bridge.py   # PoC 2 (audio + tools)
# o
.venv/bin/python poc3_video/bridge_video.py --debug   # PoC 3 (audio + video)
```

Iniciás un voice chat en el grupo desde tu cuenta personal; el bridge se entera, joinea, y empieza a procesar audio.

## Tools de infra (PoC 2)

`poc2_tgcalls/infra_tools.py` registra 7 funciones read-only que Gemini Live puede invocar:

- `get_gpu_status`, `is_service_active(service)` — consulta a un GPU switchboard local (configurable por env var `SWITCHBOARD_URL`).
- `get_nodes_status`, `get_pods_status(namespace?)`, `get_pod_logs(pod, namespace, tail?)`, `get_namespaces`, `get_services(namespace?)` — kubectl local.

Si no tenés ni switchboard ni kubectl, las tools devuelven `{"error": "..."}` y la conversación sigue normal.

## Costos

Medidos en sesiones reales:

| Modo | Costo (5 min) |
|---|---|
| Audio-only (PoC 2) | ~$0.04 USD |
| Audio + video (PoC 3) | ~$0.10 USD |

Tarifa Gemini Live (referencia, abril 2026):
- Audio in / video in: $3.00 / 1M tokens
- Audio out: $12.00 / 1M tokens
- Video: 258 tokens fijos por imagen (1 fps default)

## Gotchas resumidos

Los detalles están en el blog. Lista corta:

- **WebRTC `ptime = 10ms`, no 20ms** — confiá en el [example oficial](https://github.com/pytgcalls/pytgcalls/blob/master/example/frame_sending/example_frame_sending.py).
- **`hydrogram` en lugar de `pyrogram`** — `pyrogram 2.0.106` no tiene `GroupcallForbidden`.
- **Server-side VAD necesita silencio puro** — aplicá noise gate antes de mandar a Gemini.
- **`hydrogram` cachea participants** — bypassear pidiendo participantes "frescos" (sin pasar de ~1 cada 3s para evitar `FLOOD_WAIT`).
- **Modelo multimodal alucina si no llegan frames** — placeholder JPEG con texto `NO VIDEO RECEIVED FROM USER` cada 5s.
- **`__aenter__` standalone cierra el WS** — usar `async with` activo durante toda la sesión.
- **Auriculares cerrados, no opcionales** — sin ellos hay eco mic↔speaker que rompe el VAD.

## Estado

- ✅ PoC 1a, 1b, 2, 2+tools, 3 — funcionando en mi setup (Linux, Python 3.10, Hydrogram 0.2, py-tgcalls 2.2.12, Gemini 3.1 Flash Live).
- ⚠️ El bug del cache de hydrogram puede aparecer en otras versiones — el workaround está en `bridge_video.py`.
- 🚧 Modo "proactivo" (clau llama cuando detecta una anomalía) y deploy en K3s — pendientes.

## Licencia

MIT.

## Issues / PRs

Si lo probás y rompe en tu setup, abrí un issue. Si encontrás un bug que no documenté, abrí un issue también — el lab está a 4 commits de un breaking change cualquiera.
