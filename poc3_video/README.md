# PoC 3 — clau-live-video

Extiende el bridge de PoC2 para que clau **vea** lo que Carlos comparte por TG
(cámara del celular o screen sharing) y describa/responda en vivo por voz.

## Idea

Mismo voice chat de TG que usa PoC2. Carlos abre cámara o comparte pantalla
en su celu (botón nativo del client TG durante la call). El bridge:

1. Sigue capturando audio bidireccional como PoC2 (sin cambios).
2. Captura frames de video entrantes (`Device.CAMERA` o `Device.SCREEN`).
3. Submuestrea a ~1 fps, convierte a JPEG.
4. Manda los JPEGs a Gemini Live como `realtime_input` video.
5. Gemini Live responde por audio describiendo lo que ve.

Gemini 3.1 Flash Live API soporta multimodal `realtime_input` (audio + video
+ screen) — es lo mismo que hacen los botones **Webcam** / **Share Screen** de
AI Studio.

## Estado

📦 **Scaffolding inicial** — basado en `poc2_tgcalls/bridge.py` que ya está
validado para audio. Hay que verificar la API exacta de pytgcalls 2.1.1 para
recibir video frames antes de poder testear end-to-end.

## Arquitectura

```
                    TG voice chat (grupo, Carlos comparte cam/screen)
                              │
                              ▼
                       py-tgcalls 2.1.1
                       (StreamFrames in)
                       │              │
                  Device.MICROPHONE   Device.CAMERA / Device.SCREEN
                       │              │
                  PCM 48k mono     raw video frames (formato TBD)
                       │              │
                  downsample        downsample a ~1 fps
                  16k + VAD            + JPEG encode
                       │              │
                       └──────┬───────┘
                              ▼
                  Gemini Live (audio in + video in)
                  → audio out 24k mono
                  → resample 48k stereo
                  → send_frame() a TG
```

## Costos esperados

Gemini Live cobra por imagen además del audio. A 258 tokens/imagen × 1 fps:

- Conversación de 5 min = 300 imágenes × 258 tokens = 77.4k tokens visión
- Más audio: 5 min × ~32 tokens/seg = 9.6k tokens audio in
- Output audio + transcript de respuesta: variable

Para "describime lo que ves" 1 fps alcanza. Si después queremos tracking
(seguimiento de objetos, etc.) hay que subir a 2-5 fps y los costos
escalan lineal. Este lab es **proof of concept**, no se deja corriendo
24/7 — se enciende cuando se quiere demostrar.

## Setup

Reusa todo el venv y `.env` de PoC2. Solo agrega Pillow (JPEG encoding).

```bash
cd labs/clau-live
.venv/bin/pip install -r poc3_video/requirements.txt
```

## Comandos

```bash
# Lanzar el bridge (mismo flujo que PoC2 — espera que se inicie un voice chat)
.venv/bin/python poc3_video/bridge_video.py

# Modo debug (verbose pytgcalls + tasas de frames recibidas)
.venv/bin/python poc3_video/bridge_video.py --debug
```

Una vez online: en el grupo TG donde está la cuenta clau-live, Carlos inicia
voice chat desde su celu y activa **cámara** o **share screen**. El bridge
joinea, escucha audio + video, manda todo a Gemini Live.

## TODOs / unknowns

- [ ] **API exacta de video en pytgcalls 2.1.1**: validar que `RecordStream`
      acepta `video=True`/`video_parameters`, y que `StreamFrames` entrega
      frames con `Device.CAMERA` y/o `Device.SCREEN` separados del MICROPHONE.
      Hay que correr una vez con `--debug` y mirar los `Update` types que
      llegan cuando Carlos prende cámara.
- [ ] **Formato de los video frames**: probablemente raw YUV420 o RGB24.
      Hay que ver el shape/stride para encodear a JPEG correctamente con PIL.
- [ ] **Resolución del frame**: TG entrega lo que el sender comparte (típico
      640x480 o 1280x720). Para Gemini 258 tokens/image conviene resize a
      ~512×512 antes del JPEG.
- [ ] **Throttling**: implementar sample 1/N para llegar a ~1 fps sin
      overhead de procesar todos los frames.
- [ ] **Costo en runtime**: log periódico de imágenes mandadas para tener
      idea del consumo durante la demo.

## Diferencias con PoC2

| Aspecto | PoC2 | PoC3 |
|---------|------|------|
| Audio in/out | ✅ | ✅ (igual, sin cambios) |
| Video in (Carlos) | — | ✅ cam o screen |
| Modelo Gemini | `gemini-3.1-flash-live-preview` | mismo |
| Tools (infra) | ✅ | ✅ (heredadas) |
| Latencia esperada | 2-5s | similar (video no bloquea audio) |
| Costo | bajo | medio (visión adicional) |

## Próximos pasos (cuando funcione)

1. Demo grabada: Carlos muestra cosas con la cámara y clau las describe.
2. Use cases concretos: leer recetas, ayudar con un problema visual,
   tour de la casa, etc.
3. Si alguien lo necesita en serio (cliente o personal): se vende como
   proyecto independiente y ahí evaluamos K3s + UI propia.
