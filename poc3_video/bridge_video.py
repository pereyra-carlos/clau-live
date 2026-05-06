"""
Bridge: TG voice chat (audio + video) <-> Gemini Live API (py-tgcalls 2.1.1).

Extiende poc2_tgcalls/bridge.py agregando captura de video frames cuando Carlos
comparte camara o pantalla en la call de TG.

Flujo:
- Audio: identico a PoC2 (record MICROPHONE -> downsample 16k -> Gemini).
- Video: record video stream -> capturar frames de Device.CAMERA / Device.SCREEN
         -> sample a ~1 fps -> JPEG encode (resize a 512x512) -> Gemini.
- Output: audio respuesta de Gemini (igual a PoC2) reproducido en el voice chat.

TODO marcados con # XXX necesitan validacion contra la API real de pytgcalls 2.1.1.
La primera corrida (--debug) va a loguear los Update types y attrs reales.
"""
import asyncio
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import resample_poly
from dotenv import load_dotenv
from google import genai
from google.genai import types

from hydrogram import Client, filters
from hydrogram.types import Message

from pytgcalls import PyTgCalls
from pytgcalls.exceptions import NotInCallError
from pytgcalls.types import (
    MediaStream, RecordStream, ExternalMedia, AudioQuality,
    StreamFrames, Frame, Direction, Device, Update,
)
from pytgcalls.types.raw import AudioParameters

# Reusamos infra_tools de PoC2 para tener function calling sin duplicar codigo
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "poc2_tgcalls"))
import infra_tools  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

API_ID = int(os.environ["TELEGRAM_API_ID"])
API_HASH = os.environ["TELEGRAM_API_HASH"]
SESSION_NAME = os.environ.get("SESSION_NAME", "clau_live")

GEMINI_KEY = os.environ["GOOGLE_API_KEY"]
GEMINI_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview")
GEMINI_VOICE = os.environ.get("GEMINI_VOICE", "Aoede")

DEBUG = "--debug" in sys.argv

# --- Audio params (iguales a PoC2) ---
TG_RATE = 48000
GEMINI_IN_RATE = 16000
GEMINI_OUT_RATE = 24000

# --- Video params ---
VIDEO_TARGET_SIZE = 512    # resize a 512x512 antes de JPEG (matches Gemini 258 tokens/image)
VIDEO_JPEG_QUALITY = 70    # q70 alcanza para descripcion + ahorra ~35% bytes vs q80

# FPS adaptativo segun estado conversacional. Periodo en segundos entre envios:
VIDEO_PERIOD_DEFAULT = 1.0     # default 1 fps
VIDEO_PERIOD_CLAU_TALKING = 3.0  # mientras clau habla, no necesita ver tanto
VIDEO_PERIOD_POST_RESPONSE = 0.7  # 5s despues de turn_complete - Carlos suele mover algo
POST_RESPONSE_WINDOW_S = 5.0

# dHash skip: si el frame nuevo difiere del ultimo enviado en menos de N bits, skip
DHASH_SKIP_THRESHOLD = 5

# Placeholder cuando NO hay video activo: imagen negra con texto literal
# "NO VIDEO RECEIVED FROM USER", se manda cada N segundos para que Gemini
# vea explicitamente que no hay video y no chamuye descripciones.
NO_VIDEO_PLACEHOLDER_PERIOD_S = 5.0

SYSTEM_INSTRUCTION = """Sos clau, asistente conversacional argentina con voz de mujer.
Estas en una llamada de voz con Carlos. Acento rioplatense, tono calido, respuestas
cortas (1-2 oraciones), conversacional. No leas listas ni markdown.

IMPORTANTE sobre video: Carlos puede compartir su camara o pantalla.
- Si recibis una imagen con texto literal "NO VIDEO RECEIVED FROM USER", significa
  que Carlos NO esta compartiendo nada. En ese caso NUNCA inventes lo que ves -
  decile honestamente "todavia no me llega tu video" o "no estoy viendo nada".
- Si recibis frames de video reales (escritorio, objetos, persona, etc), describi
  lo que efectivamente ves, NO descripciones genericas que asumen un setup tipico.
- Si te pregunta "que ves" y solo recibis el placeholder NO VIDEO, responde
  honestamente que no estas recibiendo imagen. JAMAS inventes monitor/teclado/setup.

Tenes acceso a tools para consultar el estado de la infra de Carlos:
- get_gpu_status: estado general del GPU Switchboard del AI Server.
- is_service_active(service): chequea si un servicio (flux, gemma, qwen, qwen-vl) corre.

Cuando Carlos pregunte sobre estos servicios, llama la tool y responde de forma
natural y corta con la info que devuelve (no recites el JSON, traducilo a lenguaje
conversacional)."""


# ---------- Audio helpers (copiados de PoC2) ----------
def downsample_48k_to_16k(pcm48_mono: bytes, gain: float = 1.0) -> bytes:
    arr = np.frombuffer(pcm48_mono, dtype=np.int16).astype(np.float32) * gain
    out = resample_poly(arr, 16000, 48000)
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


def upsample_24k_mono_to_48k_stereo(pcm24_mono: bytes) -> bytes:
    arr = np.frombuffer(pcm24_mono, dtype=np.int16).astype(np.float32)
    up = resample_poly(arr, 48000, 24000)
    up = np.clip(up, -32768, 32767).astype(np.int16)
    stereo = np.repeat(up.reshape(-1, 1), 2, axis=1)
    return stereo.tobytes()


def rms(pcm16_bytes: bytes) -> int:
    arr = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32)
    if arr.size == 0:
        return 0
    return int(np.sqrt(np.mean(arr ** 2)))


# ---------- Video helpers ----------
def video_frame_to_pil(raw_bytes: bytes, width: int, height: int,
                       pixel_format: str = "yuv420", rotation: int = 0) -> Image.Image:
    """Decodea raw frame de pytgcalls a PIL Image final (post-rotation, post-crop
    a cuadrado VIDEO_TARGET_SIZE). NO encodea JPEG - eso es paso aparte para que
    podamos calcular dhash sobre la imagen y skipear duplicados sin gastar el
    encode JPEG.

    pytgcalls 2.2.12 entrega YUV420 planar (formato estandar WebRTC).
    """
    if pixel_format == "yuv420":
        y_size = width * height
        uv_size = y_size // 4
        if len(raw_bytes) < y_size + 2 * uv_size:
            raise ValueError(f"frame too small: {len(raw_bytes)} bytes for {width}x{height} YUV420")
        y = np.frombuffer(raw_bytes[:y_size], dtype=np.uint8).reshape(height, width)
        u = np.frombuffer(raw_bytes[y_size:y_size + uv_size], dtype=np.uint8).reshape(height // 2, width // 2)
        v = np.frombuffer(raw_bytes[y_size + uv_size:y_size + 2 * uv_size], dtype=np.uint8).reshape(height // 2, width // 2)
        u_up = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1)
        v_up = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)
        y_f = y.astype(np.float32)
        u_f = u_up.astype(np.float32) - 128.0
        v_f = v_up.astype(np.float32) - 128.0
        r = np.clip(y_f + 1.402 * v_f, 0, 255)
        g = np.clip(y_f - 0.344136 * u_f - 0.714136 * v_f, 0, 255)
        b = np.clip(y_f + 1.772 * u_f, 0, 255)
        rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
        img = Image.fromarray(rgb, mode="RGB")
    elif pixel_format == "rgb24":
        img = Image.frombytes("RGB", (width, height), raw_bytes)
    elif pixel_format == "bgr24":
        img = Image.frombytes("RGB", (width, height), raw_bytes)
        b, g, r = img.split()
        img = Image.merge("RGB", (r, g, b))
    else:
        raise ValueError(f"unknown pixel_format: {pixel_format}")

    # rotacion (celu vertical = 90)
    if rotation == 90:
        img = img.transpose(Image.ROTATE_270)
    elif rotation == 180:
        img = img.transpose(Image.ROTATE_180)
    elif rotation == 270:
        img = img.transpose(Image.ROTATE_90)

    # resize + center-crop a cuadrado VIDEO_TARGET_SIZE
    img.thumbnail((VIDEO_TARGET_SIZE * 2, VIDEO_TARGET_SIZE * 2), Image.LANCZOS)
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    if img.size[0] > VIDEO_TARGET_SIZE:
        img = img.resize((VIDEO_TARGET_SIZE, VIDEO_TARGET_SIZE), Image.LANCZOS)
    return img


def pil_to_jpeg(img: Image.Image, quality: int = 70) -> bytes:
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality)
    return out.getvalue()


def make_no_video_placeholder(size: int = VIDEO_TARGET_SIZE) -> bytes:
    """Genera una imagen JPEG negra con texto explicito 'NO VIDEO RECEIVED'.
    Mandar esto a Gemini cuando no hay camara activa hace que el modelo *vea*
    el estado y no invente descripciones genericas (que es lo que pasa si solo
    confiamos en system_instruction)."""
    img = Image.new("RGB", (size, size), (10, 10, 10))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36
        )
    except (OSError, IOError):
        font = ImageFont.load_default()
    lines = ["NO VIDEO", "RECEIVED", "FROM USER"]
    line_h = 50
    total_h = line_h * len(lines)
    y0 = (size - total_h) // 2
    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        x = (size - w) // 2
        draw.text((x, y0 + i * line_h), line, fill=(220, 220, 220), font=font)
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=70)
    return out.getvalue()


def dhash(img: Image.Image, hash_size: int = 8) -> np.ndarray:
    """Difference hash perceptual: resize a (hash_size+1)xhash_size grayscale,
    compara cada pixel con el de su izquierda. Devuelve 64 bools.

    Hamming distance entre dos dhashes:
    - 0-2  bits: frames practicamente identicos (ruido sensor)
    - 3-10 bits: cambio sutil (movimiento leve, mismo objeto)
    - >10  bits: cambio real (otro objeto/escena)
    """
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    return (arr[:, 1:] > arr[:, :-1]).flatten()


def drain_queue(q: asyncio.Queue):
    while not q.empty():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            break


class ClauLiveVideoBridge:
    NOISE_GATE_RMS = 400

    def __init__(self):
        self.app = Client(
            name=SESSION_NAME,
            api_id=API_ID,
            api_hash=API_HASH,
            workdir=str(ROOT / "poc2_tgcalls"),  # reusa misma .session que PoC2
        )
        self.calls = PyTgCalls(self.app)
        self.gen_client = genai.Client(api_key=GEMINI_KEY)

        self.gemini_session = None
        self.in_buf: bytearray = bytearray()
        self.play_buf: bytearray = bytearray()
        self.play_lock = asyncio.Lock()
        self.mute_evt = asyncio.Event()

        # Video: solo guardamos el ULTIMO frame recibido (con metadata) y un sender
        # async lo agarra a 1 fps. Asi descartamos frames sin overhead.
        self.last_video_frame: tuple[bytes, int, int, str] | None = None
        self.video_lock = asyncio.Lock()
        self.video_active = False  # se prende cuando llega el primer Device.CAMERA/SCREEN
        self.frames_sent_to_gemini = 0
        self.frames_received_total = 0
        # Audio counters (para stats finales)
        self.audio_chunks_in = 0   # 100ms chunks mandados a Gemini
        self.audio_bytes_out = 0   # bytes de PCM 24k recibidos de Gemini (clau hablando)
        self.session_start_t: float | None = None
        # Video performance stats
        self.frames_skipped_by_hash = 0
        self.placeholders_sent = 0
        # Estado conversacional para FPS adaptativo
        self.clau_speaking = False
        self.last_turn_complete_t: float | None = None
        # Placeholder JPEG generado una vez en startup
        self.no_video_jpeg = make_no_video_placeholder()

        self.active_chat_id: int | None = None
        self.stop = asyncio.Event()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.vc_done: asyncio.Event | None = None

    # ---------- Audio input ingestion ----------
    def _ingest_audio_frame(self, pcm48_mono: bytes):
        if rms(pcm48_mono) < self.NOISE_GATE_RMS:
            silent_len = len(pcm48_mono) // 6
            self.in_buf.extend(b"\x00" * silent_len)
            return
        pcm16 = downsample_48k_to_16k(pcm48_mono, gain=1.0)
        self.in_buf.extend(pcm16)

    # ---------- Video input ingestion ----------
    def _ingest_video_frame(self, fr: Frame, device: Device):
        """Guardamos solo el ultimo frame (frame-skipping natural).
        El sender loop a 1fps lo lee y manda a Gemini.

        pytgcalls 2.2.12: dims vienen en fr.info.width / fr.info.height.
        Pixel format no expuesto -> asumimos YUV420 (estandar WebRTC) y
        validamos por size: w*h*1.5 bytes.
        """
        self.frames_received_total += 1
        try:
            raw = fr.frame
            width = fr.info.width
            height = fr.info.height
            rotation = fr.info.rotation
            expected_yuv420 = width * height * 3 // 2
            if width <= 0 or height <= 0:
                if DEBUG: print(f"[video] frame con dims invalidas: {width}x{height}", flush=True)
                return
            if len(raw) != expected_yuv420:
                if DEBUG and self.frames_received_total <= 3:
                    print(f"[video] WARN: size {len(raw)} != YUV420 esperado {expected_yuv420} "
                          f"para {width}x{height} (formato puede ser otro)", flush=True)
            self.last_video_frame = (raw, width, height, "yuv420", rotation)
            self.video_active = True
            if DEBUG and self.frames_received_total % 30 == 1:
                print(f"[video] in: {self.frames_received_total} frames "
                      f"({width}x{height} rot={rotation}, device={device.name}, "
                      f"size={len(raw)} bytes)", flush=True)
        except Exception as e:
            if DEBUG: print(f"[video] ingest err: {type(e).__name__}: {e}", flush=True)

    # ---------- Handlers ----------
    def register_handlers(self):
        @self.calls.on_update()
        async def on_call_update(_, update: Update):
            if isinstance(update, StreamFrames):
                if update.direction != Direction.INCOMING:
                    return
                if update.device == Device.MICROPHONE:
                    for fr in update.frames:
                        self._ingest_audio_frame(fr.frame)
                elif update.device in (Device.CAMERA, Device.SCREEN):
                    for fr in update.frames:
                        self._ingest_video_frame(fr, update.device)
                else:
                    if DEBUG:
                        print(f"[update] device desconocido: {update.device}", flush=True)
            else:
                # log TODO update no-StreamFrames en debug, util para ver
                # UpdatedGroupCallParticipant cuando Carlos prende camara/screen
                if DEBUG:
                    print(f"[pytgcalls] update: {type(update).__name__}: {update!r}", flush=True)

        @self.app.on_message(filters.video_chat_started)
        async def on_voice_chat_started(_, message: Message):
            chat_id = message.chat.id
            print(f"[bridge] video_chat_started en chat_id={chat_id} "
                  f"({message.chat.title})", flush=True)
            await self.join_voice_chat(chat_id)

        @self.app.on_message(filters.video_chat_ended)
        async def on_voice_chat_ended(_, message: Message):
            print(f"[bridge] video_chat_ended en chat_id={message.chat.id}", flush=True)
            await self.leave_voice_chat()

    # ---------- Gemini config ----------
    def gemini_config(self):
        tools = [
            types.Tool(function_declarations=infra_tools.gemini_tool_declarations())
        ]
        return types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=GEMINI_VOICE)
                )
            ),
            system_instruction=SYSTEM_INSTRUCTION,
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            tools=tools,
        )

    # ---------- Sender to TG (audio out, igual a PoC2) ----------
    async def sender_loop(self, chat_id: int):
        FRAME_MS = 10
        FRAME_BYTES = int(48000 * FRAME_MS / 1000) * 2 * 2
        FRAME_DURATION = FRAME_MS / 1000.0
        SILENCE = b"\x00" * FRAME_BYTES
        PREBUFFER_BYTES = FRAME_BYTES * 8

        next_t = time.monotonic()
        buffering = True
        while not self.stop.is_set() and not (self.vc_done and self.vc_done.is_set()):
            async with self.play_lock:
                if self.mute_evt.is_set():
                    self.play_buf.clear()
                    buffering = True
                    frame = SILENCE
                elif buffering:
                    if len(self.play_buf) >= PREBUFFER_BYTES:
                        buffering = False
                        frame = bytes(self.play_buf[:FRAME_BYTES])
                        del self.play_buf[:FRAME_BYTES]
                    else:
                        frame = SILENCE
                elif len(self.play_buf) >= FRAME_BYTES:
                    frame = bytes(self.play_buf[:FRAME_BYTES])
                    del self.play_buf[:FRAME_BYTES]
                else:
                    buffering = True
                    frame = SILENCE

            try:
                await self.calls.send_frame(
                    chat_id, Device.MICROPHONE, frame,
                    Frame.Info(capture_time=int(time.time() * 1000)),
                )
            except NotInCallError:
                # voice chat ended -> shutdown limpio, no spamear
                return
            except Exception as e:
                if DEBUG: print(f"[bridge] send_frame err: {type(e).__name__}: {e}", flush=True)

            next_t += FRAME_DURATION
            delay = next_t - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            elif delay < -0.5:
                next_t = time.monotonic()

    # ---------- Audio in pump (igual a PoC2) ----------
    async def gemini_audio_sender_loop(self, session):
        CHUNK_MS = 100
        CHUNK_BYTES = int(GEMINI_IN_RATE * CHUNK_MS / 1000) * 2
        while not self.stop.is_set() and not (self.vc_done and self.vc_done.is_set()):
            if len(self.in_buf) >= CHUNK_BYTES:
                chunk = bytes(self.in_buf[:CHUNK_BYTES])
                del self.in_buf[:CHUNK_BYTES]
                try:
                    await session.send_realtime_input(
                        audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={GEMINI_IN_RATE}")
                    )
                    self.audio_chunks_in += 1
                except Exception as e:
                    print(f"[bridge] send audio err: {type(e).__name__}: {e}", flush=True)
                    return
            else:
                await asyncio.sleep(0.02)

    # ---------- Video in pump (FPS adaptativo + dHash skip) ----------
    def _current_video_period(self) -> float:
        """Periodo entre envios de video segun estado conversacional."""
        if self.clau_speaking:
            return VIDEO_PERIOD_CLAU_TALKING
        if self.last_turn_complete_t is not None:
            elapsed = time.monotonic() - self.last_turn_complete_t
            if elapsed < POST_RESPONSE_WINDOW_S:
                return VIDEO_PERIOD_POST_RESPONSE
        return VIDEO_PERIOD_DEFAULT

    async def gemini_video_sender_loop(self, session):
        """Periodicamente agarra el ultimo frame recibido, lo decodea, calcula
        dhash y compara con el del ultimo enviado: si cambio menos de
        DHASH_SKIP_THRESHOLD bits, skip (no mandar a Gemini, ahorra costo).
        Periodo dinamico segun estado conversacional (ver _current_video_period).

        Si NO hay video activo, manda un placeholder 'NO VIDEO RECEIVED' cada
        NO_VIDEO_PLACEHOLDER_PERIOD_S segundos para que Gemini vea explicitamente
        el estado (sin esto el modelo chamuya descripciones genericas).
        """
        last_sent_id = -1
        last_dhash: np.ndarray | None = None
        last_placeholder_t = 0.0
        while not self.stop.is_set() and not (self.vc_done and self.vc_done.is_set()):
            await asyncio.sleep(self._current_video_period())
            if not self.video_active or self.last_video_frame is None:
                # Mandar placeholder NO VIDEO cada NO_VIDEO_PLACEHOLDER_PERIOD_S seg
                now = time.monotonic()
                if now - last_placeholder_t >= NO_VIDEO_PLACEHOLDER_PERIOD_S:
                    last_placeholder_t = now
                    try:
                        await session.send_realtime_input(
                            video=types.Blob(data=self.no_video_jpeg,
                                             mime_type="image/jpeg")
                        )
                        self.placeholders_sent += 1
                        last_dhash = None  # invalida hash, proximo frame real cuenta como nuevo
                        if DEBUG and self.placeholders_sent % 3 == 1:
                            print(f"[video] placeholder NO_VIDEO enviado "
                                  f"(total={self.placeholders_sent})", flush=True)
                    except Exception as e:
                        if DEBUG: print(f"[video] placeholder send err: "
                                        f"{type(e).__name__}: {e}", flush=True)
                continue
            current_id = self.frames_received_total
            if current_id == last_sent_id:
                continue
            last_sent_id = current_id

            raw, w, h, pf, rotation = self.last_video_frame
            try:
                img = video_frame_to_pil(raw, w, h, pixel_format=pf, rotation=rotation)
            except Exception as e:
                if DEBUG: print(f"[video] decode err: {type(e).__name__}: {e}", flush=True)
                continue

            # dHash skip: si el frame es practicamente identico al anterior, no mandar
            cur_dhash = dhash(img)
            if last_dhash is not None:
                diff_bits = int(np.count_nonzero(cur_dhash != last_dhash))
                if diff_bits < DHASH_SKIP_THRESHOLD:
                    self.frames_skipped_by_hash += 1
                    if DEBUG and self.frames_skipped_by_hash % 10 == 1:
                        print(f"[video] skip frame duplicado (dhash diff={diff_bits} bits, "
                              f"total skipped={self.frames_skipped_by_hash})", flush=True)
                    continue

            jpeg = pil_to_jpeg(img, quality=VIDEO_JPEG_QUALITY)
            try:
                await session.send_realtime_input(
                    video=types.Blob(data=jpeg, mime_type="image/jpeg")
                )
                last_dhash = cur_dhash
                self.frames_sent_to_gemini += 1
                if DEBUG and self.frames_sent_to_gemini % 5 == 0:
                    period = self._current_video_period()
                    print(f"[video] sent {self.frames_sent_to_gemini} frames a Gemini "
                          f"({len(jpeg)} bytes ult, period={period:.1f}s, "
                          f"skipped={self.frames_skipped_by_hash})", flush=True)
            except Exception as e:
                print(f"[bridge] send video err: {type(e).__name__}: {e}", flush=True)
                return

    # ---------- Receive (igual a PoC2) ----------
    async def gemini_receiver_loop(self, session):
        try:
            while not self.stop.is_set() and not self.vc_done.is_set():
                in_text, out_text = "", ""
                async for msg in session.receive():
                    if self.stop.is_set() or self.vc_done.is_set():
                        return
                    if msg.tool_call:
                        function_responses = []
                        for fc in msg.tool_call.function_calls:
                            print(f"[tool] {fc.name}({dict(fc.args) if fc.args else {}})", flush=True)
                            result = await infra_tools.dispatch(
                                fc.name, dict(fc.args) if fc.args else {}
                            )
                            function_responses.append(types.FunctionResponse(
                                id=fc.id, name=fc.name, response={"result": result},
                            ))
                        await session.send_tool_response(function_responses=function_responses)
                        continue
                    if not msg.server_content:
                        continue
                    sc = msg.server_content
                    if sc.input_transcription and sc.input_transcription.text:
                        in_text += sc.input_transcription.text
                    if sc.output_transcription and sc.output_transcription.text:
                        out_text += sc.output_transcription.text
                    if sc.model_turn:
                        self.mute_evt.clear()
                        # clau empezo a hablar -> bajar FPS de video (no necesita ver tanto)
                        self.clau_speaking = True
                        for p in sc.model_turn.parts:
                            if p.inline_data and p.inline_data.data:
                                self.audio_bytes_out += len(p.inline_data.data)
                                stereo = upsample_24k_mono_to_48k_stereo(p.inline_data.data)
                                async with self.play_lock:
                                    self.play_buf.extend(stereo)
                    if sc.interrupted:
                        self.mute_evt.set()
                        self.clau_speaking = False
                        if DEBUG: print("[gemini] sc.interrupted", flush=True)
                    if sc.turn_complete:
                        # clau termino -> ventana post-respuesta con FPS mas alto
                        # (Carlos suele mover el celu para mostrar lo siguiente)
                        self.clau_speaking = False
                        self.last_turn_complete_t = time.monotonic()
                        if in_text.strip() or out_text.strip():
                            print(f"\n[Carlos] {in_text.strip()}", flush=True)
                            print(f"[clau]   {out_text.strip()}", flush=True)
                        break
        except Exception as e:
            print(f"[gemini] receive err: {type(e).__name__}: {e}", flush=True)

    # ---------- Workaround: forzar suscripcion a video streams ----------
    async def video_subscriber_loop(self, chat_id: int):
        """pytgcalls solo se suscribe a video streams cuando llega un
        UpdatedGroupCallParticipant via MTProto. Hydrogram no propaga ese
        update bien, asi que el cache de pytgcalls queda stale (sin video_info)
        y nunca se suscribe.

        Workaround: en lugar de get_group_call_participants (que usa cache),
        usamos get_participants(input_call) que hace el call MTProto fresh.
        Ese si devuelve participants con video_info / presentation_info
        populados cuando estan compartiendo.

        Periodo adaptativo: 1s mientras no hay subs activas (reacciona rapido
        cuando Carlos arranca a compartir camara/screen post-join), 3s una vez
        hay alguna sub activa (no es urgente detectar cambios despues).
        """
        await asyncio.sleep(1.0)  # delay corto inicial, voice chat se estabiliza
        seen_camera_endpoints: set[str] = set()
        seen_screen_endpoints: set[str] = set()
        poll_n = 0
        # Telegram rate-limita phone.GetGroupParticipants (~1/3s);
        # valores menores disparan FLOOD_WAIT_X de 10+ segundos -> peor que ir lento.
        POLL_FAST = 3.0  # sin subs activas
        POLL_SLOW = 5.0  # con al menos una sub activa
        while not self.stop.is_set() and not (self.vc_done and self.vc_done.is_set()):
            poll_n += 1
            try:
                # call fresh MTProto: el bind_client (HydrogramClient) tiene
                # _cache y get_participants; _app es un wrapper que solo expone
                # get_group_call_participants (cached) -> hay que ir al bind real
                bind = self.calls._app._bind_client
                input_call = await bind._cache.get_full_chat(chat_id)
                if input_call is None:
                    if DEBUG: print(f"[subs poll #{poll_n}] no input_call cached aun",
                                    flush=True)
                    await asyncio.sleep(POLL_FAST)
                    continue
                participants = await bind.get_participants(input_call)
                if DEBUG and poll_n <= 3:
                    print(f"[subs poll #{poll_n}] {len(participants)} participants:",
                          flush=True)
                    for p in participants:
                        print(f"  user_id={p.user_id} "
                              f"video_camera={getattr(p, 'video_camera', '?')} "
                              f"screen_sharing={getattr(p, 'screen_sharing', '?')} "
                              f"video_info={'YES' if getattr(p, 'video_info', None) else 'no'} "
                              f"presentation_info={'YES' if getattr(p, 'presentation_info', None) else 'no'}",
                              flush=True)

                # asegurar _call_sources existe
                from pytgcalls.types.calls import CallSources
                if chat_id not in self.calls._call_sources:
                    self.calls._call_sources[chat_id] = CallSources()
                cs = self.calls._call_sources[chat_id]

                for p in participants:
                    vinfo = getattr(p, "video_info", None)
                    pinfo = getattr(p, "presentation_info", None)
                    if vinfo and vinfo.endpoint not in seen_camera_endpoints:
                        print(f"[bridge] suscribiendo a CAMERA de user {p.user_id} "
                              f"endpoint={vinfo.endpoint}", flush=True)
                        try:
                            await self.calls._binding.add_incoming_video(
                                chat_id, vinfo.endpoint, vinfo.sources,
                            )
                            cs.camera[p.user_id] = vinfo.endpoint
                            seen_camera_endpoints.add(vinfo.endpoint)
                            print(f"[bridge] CAMERA suscrita OK", flush=True)
                        except Exception as e:
                            print(f"[bridge] add_incoming_video CAMERA err: "
                                  f"{type(e).__name__}: {e}", flush=True)
                    if pinfo and pinfo.endpoint not in seen_screen_endpoints:
                        print(f"[bridge] suscribiendo a SCREEN de user {p.user_id} "
                              f"endpoint={pinfo.endpoint}", flush=True)
                        try:
                            await self.calls._binding.add_incoming_video(
                                chat_id, pinfo.endpoint, pinfo.sources,
                            )
                            cs.presentation[p.user_id] = pinfo.endpoint
                            seen_screen_endpoints.add(pinfo.endpoint)
                            print(f"[bridge] SCREEN suscrita OK", flush=True)
                        except Exception as e:
                            print(f"[bridge] add_incoming_video SCREEN err: "
                                  f"{type(e).__name__}: {e}", flush=True)
            except Exception as e:
                if DEBUG: print(f"[bridge] subs loop err: {type(e).__name__}: {e}",
                                flush=True)
            # Adaptativo: lento si ya tenemos sub, rapido si todavia no
            has_subs = bool(seen_camera_endpoints or seen_screen_endpoints)
            await asyncio.sleep(POLL_SLOW if has_subs else POLL_FAST)

    # ---------- Conversation orchestration ----------
    async def conversation_loop(self, session, chat_id: int):
        tasks = [
            asyncio.create_task(self.sender_loop(chat_id)),
            asyncio.create_task(self.gemini_audio_sender_loop(session)),
            asyncio.create_task(self.gemini_video_sender_loop(session)),
            asyncio.create_task(self.gemini_receiver_loop(session)),
            asyncio.create_task(self.video_subscriber_loop(chat_id)),
        ]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
                try: await t
                except (asyncio.CancelledError, Exception): pass
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
                    try: await t
                    except (asyncio.CancelledError, Exception): pass

    # ---------- Voice chat lifecycle ----------
    async def _vc_session(self, chat_id: int):
        try:
            async with self.gen_client.aio.live.connect(
                model=GEMINI_MODEL, config=self.gemini_config()
            ) as session:
                try:
                    await self.calls.play(
                        chat_id,
                        MediaStream(
                            media_path=ExternalMedia.AUDIO,
                            audio_parameters=AudioParameters(48000, 2),
                        ),
                    )
                    # pytgcalls 2.2.12: flags separados camera/screen, ambos True para
                    # captar lo que Carlos comparta (cam celu o screen). Si comparte una
                    # u otra, llegan StreamFrames con device=CAMERA o SCREEN.
                    await self.calls.record(
                        chat_id,
                        RecordStream(
                            audio=True,
                            audio_parameters=AudioParameters(48000, 1),
                            camera=True,
                            screen=True,
                        ),
                    )
                except Exception as e:
                    print(f"[bridge] error joining: {type(e).__name__}: {e}", flush=True)
                    return

                print(f"[bridge] join OK chat_id={chat_id}, conversacion abierta (audio+video)",
                      flush=True)
                self.gemini_session = session
                self.session_start_t = time.monotonic()
                self.vc_done = asyncio.Event()
                conv_task = asyncio.create_task(self.conversation_loop(session, chat_id))
                done_task = asyncio.create_task(self.vc_done.wait())
                done, pending = await asyncio.wait(
                    [conv_task, done_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()
                    try: await t
                    except (asyncio.CancelledError, Exception): pass
        finally:
            self.gemini_session = None
            self.active_chat_id = None
            self._print_session_stats(chat_id)

    def _print_session_stats(self, chat_id: int):
        """Resumen de la sesion al cerrar: tiempo, frames, costo estimado.

        Pricing (Gemini Live API, paid tier 2026-05):
        - Audio in:  $3.00 / 1M tokens, ~32 tokens/seg
        - Audio out: $12.00 / 1M tokens, ~32 tokens/seg
        - Video in:  $3.00 / 1M tokens, 258 tokens / image (a media resolution)
        Numeros aproximados, sirve como orden de magnitud.
        """
        duration_s = (time.monotonic() - self.session_start_t) if self.session_start_t else 0.0

        # tokens estimados
        audio_in_secs = self.audio_chunks_in * 0.1  # 100ms por chunk
        audio_out_secs = self.audio_bytes_out / (24000 * 2)  # 24k mono 16-bit
        audio_in_tokens = int(audio_in_secs * 32)
        audio_out_tokens = int(audio_out_secs * 32)
        video_tokens = (self.frames_sent_to_gemini + self.placeholders_sent) * 258
        total_tokens = audio_in_tokens + audio_out_tokens + video_tokens

        # costo USD
        cost_audio_in = audio_in_tokens / 1_000_000 * 3.00
        cost_audio_out = audio_out_tokens / 1_000_000 * 12.00
        cost_video = video_tokens / 1_000_000 * 3.00
        cost_total = cost_audio_in + cost_audio_out + cost_video

        print(f"\n[bridge] === sesion cerrada chat_id={chat_id} ===", flush=True)
        print(f"[stats] duracion: {duration_s:.1f}s ({duration_s/60:.1f} min)", flush=True)
        print(f"[stats] audio in:  {self.audio_chunks_in} chunks ({audio_in_secs:.1f}s) "
              f"~{audio_in_tokens} tok  ${cost_audio_in:.4f}", flush=True)
        print(f"[stats] audio out: {audio_out_secs:.1f}s "
              f"~{audio_out_tokens} tok  ${cost_audio_out:.4f}", flush=True)
        # Ahorro por dHash: candidates a mandar = sent + skipped
        candidates = self.frames_sent_to_gemini + self.frames_skipped_by_hash
        skip_pct = (self.frames_skipped_by_hash / candidates * 100) if candidates else 0.0
        savings_video_usd = (self.frames_skipped_by_hash * 258) / 1_000_000 * 3.00

        print(f"[stats] video:     in={self.frames_received_total} -> "
              f"sent={self.frames_sent_to_gemini}, skipped_by_hash={self.frames_skipped_by_hash} "
              f"({skip_pct:.0f}% ahorro), placeholders_NO_VIDEO={self.placeholders_sent}",
              flush=True)
        print(f"[stats]            tokens video: ~{video_tokens}  costo: ${cost_video:.4f} "
              f"(ahorrado ~${savings_video_usd:.4f})", flush=True)
        print(f"[stats] total: ~{total_tokens} tokens  ${cost_total:.4f} USD", flush=True)

    async def join_voice_chat(self, chat_id: int):
        if self.active_chat_id is not None:
            print(f"[bridge] ya estoy en chat {self.active_chat_id}, ignorando", flush=True)
            return
        self.active_chat_id = chat_id
        print(f"[bridge] uniendome a voice chat de {chat_id}...", flush=True)
        asyncio.create_task(self._vc_session(chat_id))

    async def leave_voice_chat(self):
        if self.active_chat_id is None:
            return
        chat_id = self.active_chat_id
        try:
            await self.calls.leave_call(chat_id)
        except NotInCallError:
            pass  # ya salimos
        except AttributeError:
            # bug conocido: pytgcalls referencia hydrogram.errors.GroupcallForbidden
            # que no existe en hydrogram. Es no-op al cerrar, ignorar silencioso.
            pass
        except Exception as e:
            if DEBUG: print(f"[bridge] leave err: {type(e).__name__}: {e}", flush=True)
        if hasattr(self, "vc_done") and self.vc_done is not None:
            self.vc_done.set()

    async def run(self):
        self.loop = asyncio.get_running_loop()
        self.register_handlers()
        await self.app.start()
        await self.calls.start()
        me = await self.app.get_me()
        print(f"[bridge] online como id={me.id} (@{me.username})", flush=True)
        print("[bridge] esperando voice chats... iniciar voice chat en grupo "
              "donde clau-live este (compartir camara o pantalla durante la call)",
              flush=True)

        await self.stop.wait()

        await self.leave_voice_chat()
        try:
            await self.app.stop()
        except Exception as e:
            if DEBUG: print(f"[bridge] app.stop err: {e}", flush=True)


async def main():
    bridge = ClauLiveVideoBridge()
    loop = asyncio.get_running_loop()

    def on_sigint():
        print("\n[bridge] cerrando...", flush=True)
        bridge.stop.set()

    import signal
    loop.add_signal_handler(signal.SIGINT, on_sigint)
    loop.add_signal_handler(signal.SIGTERM, on_sigint)

    await bridge.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
