"""
Genera fixtures de audio (Carlos hablándole a clau) para alimentar PoC 1
sin necesitar micrófono.

Output: fixtures/<idx>_<slug>.wav (PCM 16kHz mono 16-bit, listo para Gemini Live input).
"""
import os
import sys
import wave
import re
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

TTS_MODEL = "gemini-3.1-flash-tts-preview"
TTS_VOICE = "Charon"  # Voz masculina-ish para no confundir con la de clau (Aoede)

# Frases típicas que Carlos le diría en una call a clau
PROMPTS = [
    ("saludo",        "Hola clau, ¿cómo andás? ¿Me escuchás bien?"),
    ("estado_infra",  "Che, decime cómo está la infra ahora. ¿K3s todo verde?"),
    ("idea_lab",      "Tengo una idea para un lab nuevo. ¿Te tiro la idea y me decís qué pensás?"),
    ("interrupcion",  "Pará, pará, esperá un toque, dejame pensar."),
    ("pregunta_corta","¿Qué hora es allá?"),
    ("cierre",        "Bueno, gracias clau, después seguimos. Chau."),
]

STYLE = "Decilo con acento rioplatense argentino, voz natural y relajada, como un porteño hablando con un amigo:\n\n"


def ensure_16k_mono_pcm16(audio_bytes: bytes, src_rate: int = 24000) -> bytes:
    """Gemini TTS devuelve PCM 24kHz 16-bit. Bajar a 16k mono para Gemini Live input."""
    arr = np.frombuffer(audio_bytes, dtype=np.int16)
    if src_rate == 16000:
        return audio_bytes
    # resample_poly maneja bien down/up sampling con filtro anti-alias
    resampled = resample_poly(arr.astype(np.float32), 16000, src_rate)
    resampled = np.clip(resampled, -32768, 32767).astype(np.int16)
    return resampled.tobytes()


def write_wav(path: Path, pcm: bytes, rate: int = 16000) -> float:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return len(pcm) / (rate * 2)


def main():
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    out_dir = Path(__file__).resolve().parents[1] / "fixtures"
    out_dir.mkdir(exist_ok=True)

    print(f"[gen_fixtures] modelo={TTS_MODEL} voz={TTS_VOICE} target=16kHz/mono/16bit")
    print(f"[gen_fixtures] {len(PROMPTS)} fixtures → {out_dir}\n")

    for idx, (slug, text) in enumerate(PROMPTS, 1):
        print(f"  [{idx}/{len(PROMPTS)}] {slug}: {text[:60]}...")
        try:
            response = client.models.generate_content(
                model=TTS_MODEL,
                contents=STYLE + text,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=TTS_VOICE,
                            )
                        )
                    ),
                ),
            )
            raw = response.candidates[0].content.parts[0].inline_data.data
            pcm16k = ensure_16k_mono_pcm16(raw, src_rate=24000)
            path = out_dir / f"{idx:02d}_{slug}.wav"
            dur = write_wav(path, pcm16k, rate=16000)
            print(f"      OK → {path.name} ({dur:.1f}s, {len(pcm16k)} bytes)")
        except Exception as e:
            print(f"      ERROR: {type(e).__name__}: {e}", file=sys.stderr)

    print("\n[gen_fixtures] Done.")


if __name__ == "__main__":
    main()
