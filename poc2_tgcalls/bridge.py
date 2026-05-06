"""
Bridge: TG voice chat <-> Gemini Live API (py-tgcalls 2.1.1).

Flujo:
- PyRogram (cuenta AI-Home) escucha eventos de voice chat.
- Cuando alguien inicia voice chat en un grupo donde AI-Home esta, se une.
- record(ExternalMedia, mono 48k) -> StreamFrames INCOMING -> VAD client-side
  -> resample 16k -> Gemini Live (audio in).
- Gemini Live (audio out 24k mono) -> upsample 48k mono -> send_frame() -> TG.
- Interrupciones: si Carlos habla mientras clau responde, mute_evt corta el envio
  inmediato de frames hacia TG.

Reusa el patron de turnos / interrupcion validado en poc1_local/mic_live.py (v4).
"""
import asyncio
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from dotenv import load_dotenv
from google import genai
from google.genai import types

from hydrogram import Client, filters
from hydrogram.types import Message

from pytgcalls import PyTgCalls
from pytgcalls.types import (
    MediaStream, RecordStream, ExternalMedia, AudioQuality,
    StreamFrames, Frame, Direction, Device, Update,
)
from pytgcalls.types.raw import AudioParameters

import infra_tools  # mismo directorio que bridge.py

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

API_ID = int(os.environ["TELEGRAM_API_ID"])
API_HASH = os.environ["TELEGRAM_API_HASH"]
SESSION_NAME = os.environ.get("SESSION_NAME", "clau_live")

GEMINI_KEY = os.environ["GOOGLE_API_KEY"]
GEMINI_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview")
GEMINI_VOICE = os.environ.get("GEMINI_VOICE", "Aoede")

DEBUG = "--debug" in sys.argv

TG_RATE = 48000
GEMINI_IN_RATE = 16000
GEMINI_OUT_RATE = 24000

CHUNK_MS = 30
TG_CHUNK_BYTES = int(TG_RATE * CHUNK_MS / 1000) * 2  # mono int16

VAD_END_SILENCE_MS = 1500
MIN_INTERRUPT_CHUNKS = 4
POST_INTERRUPT_COOLDOWN_MS = 800
POST_TURN_COOLDOWN_MS = 400

SYSTEM_INSTRUCTION = """Sos clau, asistente conversacional argentina con voz de mujer.
Estas en una llamada de voz con Carlos. Acento rioplatense, tono calido, respuestas
cortas (1-2 oraciones), conversacional. No leas listas ni markdown.

Tenes acceso a tools para consultar el estado de la infra de Carlos:
- get_gpu_status: estado general del GPU Switchboard del AI Server (profile activo, servicios, VRAM).
- is_service_active(service): chequea si un servicio especifico (flux, gemma, qwen, qwen-vl) esta corriendo.

Cuando Carlos pregunte sobre estos servicios, llama la tool y responde de forma natural y corta
con la info que devuelve (no recites el JSON, traducilo a lenguaje conversacional)."""


def downsample_48k_to_16k(pcm48_mono: bytes, gain: float = 1.0) -> bytes:
    arr = np.frombuffer(pcm48_mono, dtype=np.int16).astype(np.float32) * gain
    out = resample_poly(arr, 16000, 48000)
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


def upsample_24k_mono_to_48k_stereo(pcm24_mono: bytes) -> bytes:
    """[unused, kept for reference] Gemini out (24k mono) -> TG (48k stereo)."""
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


class State:
    def __init__(self):
        self.in_buf = ""
        self.out_buf = ""
        self.first_response_t = None
        self.t0 = 0.0


def drain_queue(q: asyncio.Queue):
    while not q.empty():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            break


class ClauLiveBridge:
    def __init__(self):
        self.app = Client(
            name=SESSION_NAME,
            api_id=API_ID,
            api_hash=API_HASH,
            workdir=str(ROOT / "poc2_tgcalls"),
        )
        self.calls = PyTgCalls(self.app)
        self.gen_client = genai.Client(api_key=GEMINI_KEY)

        self.gemini_session = None
        # Buffer de audio entrante (TG -> Gemini), 16k mono PCM16. Se drena en sender_to_gemini.
        self.in_buf: bytearray = bytearray()
        self.in_lock = asyncio.Lock()
        # Ring buffer continuo de PCM 48k stereo hacia TG (sender drena 20ms/cada 20ms)
        self.play_buf: bytearray = bytearray()
        self.play_lock = asyncio.Lock()
        self.mute_evt = asyncio.Event()

        self.active_chat_id: int | None = None
        self.stop = asyncio.Event()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.vc_done: asyncio.Event | None = None

    # ---------- Audio input (TG -> Gemini buffer) ----------
    NOISE_GATE_RMS = 400  # debajo de esto: silencio puro (Gemini server-VAD detecta fin de turno)

    def _ingest_incoming_frame(self, pcm48_mono: bytes):
        """Llamado en on_update por cada Frame entrante.
        Aplica noise gate: si RMS < threshold, manda silencio puro a Gemini.
        Sin esto, el ruido residual de TG/Opus mantiene el VAD de Gemini abierto y no
        cierra el turno (Carlos tendria que mute/unmute en TG para forzar)."""
        if rms(pcm48_mono) < self.NOISE_GATE_RMS:
            # silencio puro 16k mono: 16000 samples/s * (len_pcm48 / 96000 bytes/s) = ratio 1/3
            silent_len = len(pcm48_mono) // 6  # 48k mono int16 -> 16k mono int16
            self.in_buf.extend(b"\x00" * silent_len)
            return
        pcm16 = downsample_48k_to_16k(pcm48_mono, gain=1.0)
        self.in_buf.extend(pcm16)

    # ---------- Handlers ----------
    def register_handlers(self):
        @self.calls.on_update()
        async def on_call_update(_, update: Update):
            if isinstance(update, StreamFrames):
                if update.direction != Direction.INCOMING:
                    return
                if update.device != Device.MICROPHONE:
                    return
                # update.frames: List[Frame]; cada Frame.frame son bytes PCM 48k mono
                for fr in update.frames:
                    self._ingest_incoming_frame(fr.frame)
            else:
                if DEBUG: print(f"[pytgcalls] update: {type(update).__name__}", flush=True)

        @self.app.on_message(filters.video_chat_started)
        async def on_voice_chat_started(_, message: Message):
            chat_id = message.chat.id
            print(f"[bridge] video_chat_started en chat_id={chat_id} ({message.chat.title})", flush=True)
            await self.join_voice_chat(chat_id)

        @self.app.on_message(filters.video_chat_ended)
        async def on_voice_chat_ended(_, message: Message):
            print(f"[bridge] video_chat_ended en chat_id={message.chat.id}", flush=True)
            await self.leave_voice_chat()

    # ---------- Gemini ----------
    def gemini_config(self):
        # Server-side VAD: dejamos que Gemini detecte turnos automaticamente.
        # Mandamos audio continuo, recibimos respuestas con sc.interrupted/turn_complete.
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
            # automatic_activity_detection enabled (default) -> server-side VAD
        )

    # ---------- Audio output (clau -> TG) ----------
    async def sender_loop(self, chat_id: int):
        """Stream continuo a TG: 100fps (10ms/frame, stereo 48k). WebRTC interno
        usa ptime=10ms; mandar 20ms desalinea boundaries y sale ruido garbled.
        Pre-buffer de 80ms para absorber jitter de los bursts de Gemini."""
        FRAME_MS = 10
        # 10ms stereo 48k int16 = 48000 * 0.01 * 2 channels * 2 bytes = 1920
        FRAME_BYTES = int(48000 * FRAME_MS / 1000) * 2 * 2
        FRAME_DURATION = FRAME_MS / 1000.0
        SILENCE = b"\x00" * FRAME_BYTES
        PREBUFFER_BYTES = FRAME_BYTES * 8  # 80ms

        next_t = time.monotonic()
        buffering = True  # arranca buffereando, no tira audio hasta llegar a PREBUFFER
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
                    # Underrun: el buffer se vacio mientras hablaba. Volver a buffering.
                    buffering = True
                    frame = SILENCE

            try:
                await self.calls.send_frame(
                    chat_id, Device.MICROPHONE, frame,
                    Frame.Info(capture_time=int(time.time() * 1000)),
                )
            except Exception as e:
                if DEBUG: print(f"[bridge] send_frame err: {type(e).__name__}: {e}", flush=True)

            next_t += FRAME_DURATION
            delay = next_t - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            elif delay < -0.5:
                # mucho drift acumulado, resetear (despues de pausa larga)
                next_t = time.monotonic()

    # ---------- Audio input pump (in_buf -> Gemini, audio continuo) ----------
    async def gemini_sender_loop(self, session):
        """Drena in_buf en chunks de 100ms y se los manda a Gemini.
        Server-side VAD detecta turnos automaticamente."""
        CHUNK_MS = 100
        CHUNK_BYTES = int(GEMINI_IN_RATE * CHUNK_MS / 1000) * 2  # 100ms 16k mono int16 = 3200
        while not self.stop.is_set() and not (self.vc_done and self.vc_done.is_set()):
            if len(self.in_buf) >= CHUNK_BYTES:
                chunk = bytes(self.in_buf[:CHUNK_BYTES])
                del self.in_buf[:CHUNK_BYTES]
                try:
                    await session.send_realtime_input(
                        audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={GEMINI_IN_RATE}")
                    )
                except Exception as e:
                    print(f"[bridge] send to gemini err: {type(e).__name__}: {e}", flush=True)
                    return
            else:
                await asyncio.sleep(0.02)

    # ---------- Receive Gemini -> play_buf ----------
    async def gemini_receiver_loop(self, session):
        # session.receive() devuelve un async iterator que cierra al turn_complete.
        # Hay que llamarlo en loop para cada turno.
        try:
            while not self.stop.is_set() and not self.vc_done.is_set():
                in_text, out_text = "", ""
                async for msg in session.receive():
                    if self.stop.is_set() or self.vc_done.is_set():
                        return
                    # Tool calls (function calling de Gemini Live)
                    if msg.tool_call:
                        function_responses = []
                        for fc in msg.tool_call.function_calls:
                            print(f"[tool] {fc.name}({dict(fc.args) if fc.args else {}})", flush=True)
                            result = await infra_tools.dispatch(fc.name, dict(fc.args) if fc.args else {})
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
                        # Gemini empezo a hablar -> reset mute (puede haber quedado del turn previo)
                        self.mute_evt.clear()
                        for p in sc.model_turn.parts:
                            if p.inline_data and p.inline_data.data:
                                stereo = upsample_24k_mono_to_48k_stereo(p.inline_data.data)
                                async with self.play_lock:
                                    self.play_buf.extend(stereo)
                    if sc.interrupted:
                        # Carlos hablo encima -> mutear (sender_loop vacia el buffer)
                        self.mute_evt.set()
                        if DEBUG: print("[gemini] sc.interrupted", flush=True)
                    if sc.turn_complete:
                        if in_text.strip() or out_text.strip():
                            print(f"\n[Carlos] {in_text.strip()}", flush=True)
                            print(f"[clau]   {out_text.strip()}", flush=True)
                        break  # corta el async for, vuelve a session.receive() para el proximo turno
        except Exception as e:
            print(f"[gemini] receive err: {type(e).__name__}: {e}", flush=True)

    # ---------- Conversation loop (continuo, server-side VAD) ----------
    async def conversation_loop(self, session, chat_id: int):
        sender_tg_task = asyncio.create_task(self.sender_loop(chat_id))
        sender_gemini_task = asyncio.create_task(self.gemini_sender_loop(session))
        receiver_task = asyncio.create_task(self.gemini_receiver_loop(session))
        try:
            done, pending = await asyncio.wait(
                [sender_tg_task, sender_gemini_task, receiver_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for t in pending:
                t.cancel()
                try: await t
                except (asyncio.CancelledError, Exception): pass
        finally:
            for t in (sender_tg_task, sender_gemini_task, receiver_task):
                if not t.done():
                    t.cancel()
                    try: await t
                    except (asyncio.CancelledError, Exception): pass

    # ---------- Voice chat lifecycle ----------
    async def _vc_session(self, chat_id: int):
        """Mantiene el async with del Gemini Live abierto durante toda la conversacion.
        Asegura que el WebSocket no se cierre por GC del context manager."""
        try:
            async with self.gen_client.aio.live.connect(
                model=GEMINI_MODEL, config=self.gemini_config()
            ) as session:
                # Configurar I/O en pytgcalls
                try:
                    await self.calls.play(
                        chat_id,
                        MediaStream(
                            media_path=ExternalMedia.AUDIO,
                            audio_parameters=AudioParameters(48000, 2),  # stereo 48k (estandar TG voice chat)
                        ),
                    )
                    await self.calls.record(
                        chat_id,
                        RecordStream(
                            audio=True,
                            audio_parameters=AudioParameters(48000, 1),  # nosotros pedimos mono para downsamplear a Gemini
                        ),
                    )
                except Exception as e:
                    print(f"[bridge] error joining: {type(e).__name__}: {e}", flush=True)
                    return

                print(f"[bridge] join OK chat_id={chat_id}, conversacion abierta", flush=True)
                self.gemini_session = session
                self.vc_done = asyncio.Event()
                # Esperamos hasta que video_chat_ended o stop disparen vc_done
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
            print(f"[bridge] sesion cerrada chat_id={chat_id}", flush=True)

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
        except Exception as e:
            if DEBUG: print(f"[bridge] leave err (ok si ya cerro TG): {e}", flush=True)
        if hasattr(self, "vc_done") and self.vc_done is not None:
            self.vc_done.set()

    async def run(self):
        self.loop = asyncio.get_running_loop()
        self.register_handlers()
        await self.app.start()
        await self.calls.start()
        me = await self.app.get_me()
        print(f"[bridge] online como id={me.id} (@{me.username})", flush=True)
        print("[bridge] esperando voice chats... iniciar voice chat en grupo donde AI-Home este", flush=True)

        await self.stop.wait()

        await self.leave_voice_chat()
        # py-tgcalls 2.1.1 no expone stop(); cerramos pyrogram (mtproto) y la lib se va con eso
        try:
            await self.app.stop()
        except Exception as e:
            if DEBUG: print(f"[bridge] app.stop err: {e}", flush=True)


async def main():
    bridge = ClauLiveBridge()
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
