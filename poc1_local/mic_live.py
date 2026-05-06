"""
PoC 1b v4: streaming + INTERRUPCIONES.

Diferencia con v3:
- v3: mientras clau hablaba, el mic seguía capturando pero los STARTs se ignoraban.
- v4: si Carlos habla mientras clau responde, cortamos clau y arrancamos nuevo turno.

Implementación:
- Hilo de mic captura forever, mete eventos en audio_q.
- Cola separada de playback (out_q) que se vacía en interrupción.
- Activity_handling=START_OF_ACTIVITY_INTERRUPTS le avisa al server que el nuevo
  activity_start corta el turno actual del modelo.

Uso: .venv/bin/python -u poc1_local/mic_live_v4.py [--debug]
"""
import asyncio
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-latest")
VOICE = os.environ.get("GEMINI_VOICE", "Aoede")
DEBUG = "--debug" in sys.argv

def _arg(name, default, cast=int):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default

INPUT_DEVICE = _arg("--device", None)
GAIN = _arg("--gain", 2.0, float)
VAD_END_SILENCE_MS = _arg("--vad-silence", 800, int)

CAPTURE_RATE = 48000
GEMINI_IN_RATE = 16000
OUTPUT_RATE = 24000
CHUNK_MS = 30
CAPTURE_CHUNK = int(CAPTURE_RATE * CHUNK_MS / 1000)

SYSTEM = """Sos clau, asistente conversacional argentina con voz de mujer.
Hablás con Carlos en español rioplatense, tono cálido, respuestas cortas (1-2 oraciones)."""


def downsample(pcm48: bytes, gain: float) -> bytes:
    arr = np.frombuffer(pcm48, dtype=np.int16).astype(np.float32) * gain
    out = resample_poly(arr, 16000, 48000)
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


def calibrate(stream):
    print("[clau-live] calibrando... silencio 2s.", flush=True)
    samples = []
    t_end = time.time() + 2.0
    while time.time() < t_end:
        data, _ = stream.read(CAPTURE_CHUNK)
        pcm16 = downsample(bytes(data), GAIN)
        arr = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
        samples.append(int(np.sqrt(np.mean(arr ** 2))))
    baseline = int(np.percentile(samples, 90))
    vad_start = min(max(int(baseline * 2.5), 300), 2500)
    vad_end = min(max(int(baseline * 1.5), 150), 1500)
    print(f"[clau-live] baseline={baseline} → start={vad_start} end={vad_end}", flush=True)
    return vad_start, vad_end


def mic_thread_fn(stream, vad_start, vad_end, audio_q, loop, stop_evt, cooldown):
    """Hilo: lee mic forever, detecta voz, mete eventos en audio_q.
    Eventos: ('START', pcm), ('CHUNK', pcm), ('END', None).

    cooldown: dict {"until_ms": float} — si time*1000 < until_ms, ignoramos
    los STARTs (sirve para evitar que el eco de clau o de la propia voz
    de Carlos genere nuevos turnos espurios después de una interrupción).
    """
    speaking = False
    last_voice_t = 0.0
    while not stop_evt.is_set():
        try:
            data, _ = stream.read(CAPTURE_CHUNK)
        except Exception:
            break
        pcm16 = downsample(bytes(data), GAIN)
        arr = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
        rms = int(np.sqrt(np.mean(arr ** 2)))
        now_ms = time.time() * 1000

        if not speaking and rms >= vad_start:
            # Cooldown: ignorar STARTs si estamos en periodo post-interrupt
            if now_ms < cooldown.get("until_ms", 0):
                continue
            speaking = True
            last_voice_t = now_ms
            asyncio.run_coroutine_threadsafe(audio_q.put(("START", pcm16)), loop)
            if DEBUG: print(f"[vad] >>> speech start (RMS={rms})", flush=True)
        elif speaking:
            asyncio.run_coroutine_threadsafe(audio_q.put(("CHUNK", pcm16)), loop)
            if rms >= vad_end:
                last_voice_t = now_ms
            elif now_ms - last_voice_t >= VAD_END_SILENCE_MS:
                speaking = False
                asyncio.run_coroutine_threadsafe(audio_q.put(("END", None)), loop)
                if DEBUG: print(f"[vad] <<< speech end", flush=True)


class State:
    """Estado compartido entre tasks."""
    def __init__(self):
        self.in_buf = ""
        self.out_buf = ""
        self.first_response_t = None
        self.t0 = 0.0
        self.user_started_event = asyncio.Event()  # se setea al detectar nuevo START
        self.turn_active = False  # True desde activity_start hasta turn_complete


async def player(out_stream, play_q: asyncio.Queue, stop_evt: asyncio.Event, mute_evt: asyncio.Event):
    """Reproduce chunks de la queue. Si mute_evt está set, descarta los chunks
    sin escribirlos al stream (efecto de "interrupción"). El stream PortAudio queda
    sano (no se aborta) — sólo paramos de alimentarlo, su buffer interno se vacía
    en ~50-100ms con latency='low'."""
    while not stop_evt.is_set():
        try:
            chunk = await asyncio.wait_for(play_q.get(), timeout=0.1)
        except asyncio.TimeoutError:
            continue
        if chunk is None:
            break
        if mute_evt.is_set():
            # Descartamos el chunk: estamos interrumpidos
            continue
        await asyncio.to_thread(out_stream.write, chunk)


def drain_queue(q: asyncio.Queue):
    """Vacía una asyncio.Queue de forma sincrónica."""
    while not q.empty():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            break


def hard_stop_playback(play_q: asyncio.Queue, mute_evt: asyncio.Event):
    """Corta el audio rápido sin tocar el stream PortAudio:
    1. Activamos mute_evt → el player descarta cualquier chunk siguiente
    2. Vaciamos la queue Python (chunks pendientes)
    El audio que ya está en el buffer del SO sigue (50-100ms con latency='low').
    """
    mute_evt.set()
    drain_queue(play_q)


async def conversation_loop(session, audio_q: asyncio.Queue, out_stream, cooldown: dict):
    """Loop principal: maneja N turnos secuenciales con interrupciones."""
    play_q: asyncio.Queue = asyncio.Queue()
    play_stop = asyncio.Event()
    mute_evt = asyncio.Event()  # cuando está set, player descarta chunks
    player_task = asyncio.create_task(player(out_stream, play_q, play_stop, mute_evt))

    POST_INTERRUPT_COOLDOWN_MS = 800
    POST_TURN_COOLDOWN_MS = 400

    try:
        while True:
            state = State()

            # 1. ESPERAR un nuevo START fresco. Si hay un BUFFERED_START leftover de
            # una interrupción previa, lo descartamos (los CHUNKs/END asociados también).
            initial_chunks = []
            saw_interrupt_residue = False
            while True:
                evt, payload = await audio_q.get()
                if evt == "START":
                    if saw_interrupt_residue:
                        # Ya pasó el residuo del speech de la interrupción, ahora sí.
                        initial_chunks = [payload]
                        break
                    initial_chunks = [payload]
                    break
                elif evt == "BUFFERED_START":
                    # Descartar: la interrupción solo corta, no genera turno.
                    saw_interrupt_residue = True
                    if DEBUG: print(f"[turn] descarto BUFFERED_START de interrupt previo", flush=True)
                elif evt in ("CHUNK", "END") and saw_interrupt_residue:
                    # Drenar el resto del speech de la interrupción.
                    if evt == "END" and DEBUG:
                        print(f"[turn] residuo drenado, esperando próximo START", flush=True)
                    continue

            # Reset mute al arrancar nuevo turno (clau puede volver a hablar)
            mute_evt.clear()

            state.t0 = time.time()
            if DEBUG: print(f"[turn] arranca, activity_start ({len(initial_chunks)} chunks iniciales)", flush=True)
            await session.send_realtime_input(activity_start=types.ActivityStart())
            for ch in initial_chunks:
                await session.send_realtime_input(
                    audio=types.Blob(data=ch, mime_type=f"audio/pcm;rate={GEMINI_IN_RATE}")
                )

            # 2. STREAM SEND: chunks hasta END del usuario
            async def do_stream_send():
                while True:
                    evt, payload = await audio_q.get()
                    if evt == "CHUNK":
                        await session.send_realtime_input(
                            audio=types.Blob(data=payload, mime_type=f"audio/pcm;rate={GEMINI_IN_RATE}")
                        )
                    elif evt == "END":
                        await session.send_realtime_input(activity_end=types.ActivityEnd())
                        if DEBUG: print(f"[turn] activity_end", flush=True)
                        return "user_ended"
                    elif evt == "START":
                        # No debería pasar antes de END normal — pero por las dudas
                        if DEBUG: print(f"[turn] START spurious antes de END, ignoro", flush=True)
                        continue

            send_task = asyncio.create_task(do_stream_send())

            # 3. RECEIVE: leer respuesta + watch for interrupt
            interrupt_watcher_task: asyncio.Task | None = None

            async def watch_for_interrupt():
                """Watcheamos START durante respuesta de clau. Validamos que sea voz sostenida
                (>= 120ms de chunks consecutivos) — un END muy rápido = eco/false positive.

                Cuando confirmamos: cortamos el playback INMEDIATAMENTE (mute + drain) y
                guardamos los chunks bufereados para el próximo turno."""
                MIN_INTERRUPT_CHUNKS = 4  # ~120ms (4 * 30ms) de speech sostenido
                while True:
                    evt, payload = await audio_q.get()
                    if evt != "START":
                        continue

                    buffered = [payload]
                    confirmed = False
                    while True:
                        try:
                            next_evt, next_payload = await asyncio.wait_for(audio_q.get(), timeout=0.25)
                        except asyncio.TimeoutError:
                            break
                        if next_evt == "CHUNK":
                            buffered.append(next_payload)
                            if len(buffered) >= MIN_INTERRUPT_CHUNKS:
                                confirmed = True
                                break
                        elif next_evt == "END":
                            if DEBUG: print(f"[turn] falso INTERRUPT (eco, {len(buffered)} chunks)", flush=True)
                            break
                        elif next_evt == "START":
                            buffered.append(next_payload)

                    if confirmed:
                        if DEBUG: print(f"[turn] INTERRUPT REAL ({len(buffered)} chunks) — corto playback YA", flush=True)
                        # CORTE INMEDIATO desde el watcher mismo
                        hard_stop_playback(play_q, mute_evt)
                        # NO re-poner BUFFERED_START: la interrupción solo CORTA;
                        # el próximo turno espera que Carlos hable de nuevo (sin
                        # bouncing del "no, pará" → respuesta → otra interrupción).
                        # También drenar los chunks/end pendientes en audio_q del
                        # speech actual (para no procesarlos como turno espurio).
                        return "interrupted"

            interrupted = False
            try:
                async for msg in session.receive():
                    if not msg.server_content:
                        continue
                    sc = msg.server_content

                    if sc.input_transcription and sc.input_transcription.text:
                        state.in_buf += sc.input_transcription.text
                    if sc.output_transcription and sc.output_transcription.text:
                        state.out_buf += sc.output_transcription.text
                    if sc.model_turn:
                        for p in sc.model_turn.parts:
                            if p.inline_data and p.inline_data.data:
                                if state.first_response_t is None:
                                    state.first_response_t = time.time() - state.t0
                                    # Apenas clau arranca a hablar, watcheamos interrupt
                                    if interrupt_watcher_task is None:
                                        interrupt_watcher_task = asyncio.create_task(watch_for_interrupt())
                                play_q.put_nowait(p.inline_data.data)
                    if sc.interrupted:
                        if DEBUG: print(f"[turn] server INTERRUPTED event", flush=True)
                        hard_stop_playback(play_q, mute_evt)
                    if sc.turn_complete:
                        break

                    # Chequear si hubo interrupción client-side
                    if interrupt_watcher_task and interrupt_watcher_task.done():
                        interrupted = True
                        hard_stop_playback(play_q, mute_evt)
                        break
            except Exception as e:
                print(f"[turn] error en receive: {type(e).__name__}: {e}", flush=True)

            # 4. CLEANUP del turno
            if not send_task.done():
                send_task.cancel()
                try: await send_task
                except (asyncio.CancelledError, Exception): pass

            if interrupt_watcher_task and not interrupt_watcher_task.done():
                interrupt_watcher_task.cancel()
                try: await interrupt_watcher_task
                except (asyncio.CancelledError, Exception): pass

            elapsed = time.time() - state.t0

            # Setear cooldown post-turn para evitar ecos. Más largo si fue interrupción.
            cd_ms = POST_INTERRUPT_COOLDOWN_MS if interrupted else POST_TURN_COOLDOWN_MS
            cooldown["until_ms"] = time.time() * 1000 + cd_ms

            # Si fue interrupción y el próximo turno ya quedó encolado (BUFFERED_START),
            # NO aplicar cooldown — el usuario ya está hablando.
            if interrupted and not audio_q.empty():
                cooldown["until_ms"] = 0

            # Sólo mostrar el turno si tiene contenido — silencia turnos vacíos por eco
            if state.in_buf.strip() or state.out_buf.strip():
                print(f"\n[Carlos] {state.in_buf.strip()}", flush=True)
                print(f"[clau]   {state.out_buf.strip()}", flush=True)
            if DEBUG:
                tag = "INTERRUPTED" if interrupted else "OK"
                empty = " EMPTY" if not (state.in_buf.strip() or state.out_buf.strip()) else ""
                print(f"[debug] {tag}{empty} total={elapsed:.1f}s 1er_audio={state.first_response_t}s cooldown={cd_ms}ms", flush=True)
    finally:
        play_stop.set()
        await player_task


async def main():
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE)
            )
        ),
        system_instruction=SYSTEM,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(disabled=True),
            activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS,
        ),
    )

    print(f"[clau-live v4] modelo={MODEL} voz={VOICE} gain={GAIN}x debug={DEBUG}", flush=True)

    with sd.RawInputStream(
        samplerate=CAPTURE_RATE, channels=1, dtype="int16",
        blocksize=CAPTURE_CHUNK, device=INPUT_DEVICE,
    ) as in_stream:
        vad_start, vad_end = calibrate(in_stream)

        async with client.aio.live.connect(model=MODEL, config=config) as session:
            print(f"[clau-live] conectado. hablale (podés interrumpir). Ctrl-C para salir.\n", flush=True)

            with sd.RawOutputStream(
                samplerate=OUTPUT_RATE, channels=1, dtype="int16",
                latency="low",  # buffer chico → corte rápido al mutear
            ) as out_stream:
                audio_q: asyncio.Queue = asyncio.Queue()
                stop_evt = threading.Event()
                loop = asyncio.get_running_loop()
                cooldown = {"until_ms": 0.0}

                mic_t = threading.Thread(
                    target=mic_thread_fn,
                    args=(in_stream, vad_start, vad_end, audio_q, loop, stop_evt, cooldown),
                    daemon=True,
                )
                mic_t.start()

                try:
                    await conversation_loop(session, audio_q, out_stream, cooldown)
                finally:
                    stop_evt.set()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[clau-live] chau", flush=True)
