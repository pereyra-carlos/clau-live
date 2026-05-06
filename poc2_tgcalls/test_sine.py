"""
Test aislado de velocidad de audio en TG voice chat.
Manda un sine wave 440Hz durante 5s. Si suena 1x velocidad y limpio
-> el formato/timing es correcto, problema esta en pipeline Gemini.
Si suena rapido o cortado -> problema en el sender o en el formato.

Uso:
1. Iniciar voice chat en grupo Clau-Live desde tu celu.
2. Correr este script. Va a unirse y mandar 5s de tono.
3. Cortar Ctrl-C cuando termine.
"""
import asyncio
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from hydrogram import Client, filters
from hydrogram.types import Message
from pytgcalls import PyTgCalls
from pytgcalls.types import (
    MediaStream, ExternalMedia, Frame, Device,
)
from pytgcalls.types.raw import AudioParameters

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

API_ID = int(os.environ["TELEGRAM_API_ID"])
API_HASH = os.environ["TELEGRAM_API_HASH"]
SESSION_NAME = os.environ.get("SESSION_NAME", "clau_live")

# Cambiar para experimentar:
SAMPLE_RATE = 48000
CHANNELS = 2  # 2=stereo, 1=mono
TONE_HZ = 440
DURATION_S = 5
FRAME_MS = 10  # WebRTC interno espera 10ms frames; usar 20ms desalinea el clock y sale ruido

FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)


def gen_sine_frame(phase_start: float) -> tuple[bytes, float]:
    """Genera FRAME_MS de sine wave a TONE_HZ. Devuelve (bytes, next_phase)."""
    t = (phase_start + np.arange(FRAME_SAMPLES)) / SAMPLE_RATE
    sig = (np.sin(2 * np.pi * TONE_HZ * t) * 16000).astype(np.int16)  # half amplitude
    if CHANNELS == 2:
        sig = np.repeat(sig.reshape(-1, 1), 2, axis=1)
    return sig.tobytes(), phase_start + FRAME_SAMPLES


async def main():
    app = Client(
        name=SESSION_NAME, api_id=API_ID, api_hash=API_HASH,
        workdir=str(ROOT / "poc2_tgcalls"),
    )
    calls = PyTgCalls(app)

    joined = asyncio.Event()
    target_chat_id: int | None = None

    @app.on_message(filters.video_chat_started)
    async def on_started(_, msg: Message):
        nonlocal target_chat_id
        target_chat_id = msg.chat.id
        print(f"[test] video chat detectado en {msg.chat.title} ({target_chat_id})")
        joined.set()

    await app.start()
    await calls.start()
    me = await app.get_me()
    print(f"[test] online como id={me.id}. Iniciar video chat en grupo Clau-Live YA.")

    # Esperar hasta 60s
    try:
        await asyncio.wait_for(joined.wait(), timeout=60)
    except asyncio.TimeoutError:
        print("[test] timeout esperando video chat")
        await app.stop()
        return

    print(f"[test] join al voice chat de {target_chat_id}, formato {SAMPLE_RATE}Hz {CHANNELS}ch")
    await calls.play(
        target_chat_id,
        MediaStream(
            media_path=ExternalMedia.AUDIO,
            audio_parameters=AudioParameters(SAMPLE_RATE, CHANNELS),
        ),
    )
    try:
        await calls.unmute(target_chat_id)
        print("[test] unmute OK")
    except Exception as e:
        print(f"[test] unmute err (puede ser normal si ya estaba): {e}")

    print(f"[test] enviando sine {TONE_HZ}Hz durante {DURATION_S}s...")
    phase = 0.0
    n_frames = int(DURATION_S * 1000 / FRAME_MS)
    next_t = time.monotonic()
    t_start = time.monotonic()
    for i in range(n_frames):
        frame_bytes, phase = gen_sine_frame(phase)
        send_t0 = time.monotonic()
        try:
            await calls.send_frame(
                target_chat_id, Device.MICROPHONE, frame_bytes,
                Frame.Info(capture_time=int(time.time() * 1000)),
            )
        except Exception as e:
            print(f"[test] send err: {e}")
            break
        send_dur_ms = (time.monotonic() - send_t0) * 1000
        if i % 50 == 0:
            print(f"[test] frame {i}/{n_frames} send_took={send_dur_ms:.1f}ms")
        next_t += FRAME_MS / 1000.0
        delay = next_t - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)

    elapsed = time.monotonic() - t_start
    print(f"[test] done. enviados {n_frames} frames en {elapsed:.2f}s (esperado {DURATION_S}s)")
    print(f"[test] ratio = {DURATION_S / elapsed:.2f}x (1.0 = ok, <1 = sender lento)")

    await asyncio.sleep(0.5)
    try:
        await calls.leave_call(target_chat_id)
    except Exception:
        pass
    await app.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
