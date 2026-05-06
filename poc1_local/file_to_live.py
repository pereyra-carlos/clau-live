"""
PoC 1a: alimentar un WAV (16kHz mono) a Gemini Live API y guardar la respuesta de audio.

Uso:
    python poc1_local/file_to_live.py fixtures/01_saludo.wav
    python poc1_local/file_to_live.py fixtures/02_estado_infra.wav out/respuesta_infra.wav

Modelo: gemini-3.1-flash-live-preview, voz Aoede.
"""
import asyncio
import os
import sys
import wave
import datetime as dt
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview")
VOICE = os.environ.get("GEMINI_VOICE", "Aoede")

SYSTEM_INSTRUCTION = """Sos clau, un asistente conversacional argentino con voz de mujer.
Hablás con Carlos en español rioplatense, tono cálido y relajado.
Respuestas cortas y directas (1-2 oraciones), como en una llamada real.
No leas listas ni markdown, conversá natural."""


def read_wav_pcm16(path: Path) -> tuple[bytes, int]:
    """Lee un WAV PCM 16-bit mono y devuelve (bytes, sample_rate)."""
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1, f"se esperaba mono, hay {wf.getnchannels()} canales"
        assert wf.getsampwidth() == 2, "se esperaba 16-bit PCM"
        return wf.readframes(wf.getnframes()), wf.getframerate()


def write_wav_pcm16(path: Path, pcm: bytes, rate: int) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return len(pcm) / (rate * 2)


async def converse(input_wav: Path, output_wav: Path) -> None:
    pcm, rate = read_wav_pcm16(input_wav)
    assert rate == 16000, f"Gemini Live espera 16kHz, este wav es {rate}Hz"
    print(f"[clau-live] input: {input_wav.name} ({len(pcm)} bytes, {len(pcm)/(rate*2):.1f}s)")

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE)
            )
        ),
        system_instruction=SYSTEM_INSTRUCTION,
        # Pedimos transcript del input y output para debugging
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    print(f"[clau-live] conectando a {MODEL} (voz={VOICE})...")
    t0 = asyncio.get_event_loop().time()

    async with client.aio.live.connect(model=MODEL, config=config) as session:
        print(f"[clau-live] conectado en {asyncio.get_event_loop().time()-t0:.2f}s")

        # Enviar audio en chunks (la API soporta streaming, mandamos todo de una para PoC)
        await session.send_realtime_input(
            audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")
        )
        # Marcar fin del turno del usuario para que el modelo responda
        await session.send_realtime_input(audio_stream_end=True)

        # Recibir respuesta
        response_pcm = bytearray()
        input_transcript = ""
        output_transcript = ""
        turn_complete = False

        async for msg in session.receive():
            if msg.server_content:
                sc = msg.server_content
                if sc.input_transcription and sc.input_transcription.text:
                    input_transcript += sc.input_transcription.text
                if sc.output_transcription and sc.output_transcription.text:
                    output_transcript += sc.output_transcription.text
                if sc.model_turn:
                    for part in sc.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            response_pcm.extend(part.inline_data.data)
                if sc.turn_complete:
                    turn_complete = True
                    break
                if sc.interrupted:
                    print("[clau-live] interrupted")

        elapsed = asyncio.get_event_loop().time() - t0
        print(f"[clau-live] turn_complete={turn_complete} en {elapsed:.2f}s")
        print(f"[clau-live] Carlos dijo:  {input_transcript or '(sin transcript)'}")
        print(f"[clau-live] clau dice:    {output_transcript or '(sin transcript)'}")
        print(f"[clau-live] respuesta: {len(response_pcm)} bytes PCM 24kHz")

        if response_pcm:
            dur = write_wav_pcm16(output_wav, bytes(response_pcm), rate=24000)
            print(f"[clau-live] OK → {output_wav} ({dur:.1f}s)")
        else:
            print("[clau-live] WARN: respuesta vacía")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    input_wav = Path(sys.argv[1])
    if not input_wav.is_absolute():
        input_wav = ROOT / input_wav
    if len(sys.argv) >= 3:
        output_wav = Path(sys.argv[2])
        if not output_wav.is_absolute():
            output_wav = ROOT / output_wav
    else:
        ts = dt.datetime.now().strftime("%H%M%S")
        output_wav = ROOT / "out" / f"resp_{input_wav.stem}_{ts}.wav"

    asyncio.run(converse(input_wav, output_wav))


if __name__ == "__main__":
    main()
