"""
Login interactivo para crear .session de PyRogram.

Corré esto UNA vez con la cuenta de clau-live.
Pide código SMS y guarda el session file en el cwd.
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from hydrogram import Client

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

API_ID = int(os.environ["TELEGRAM_API_ID"])
API_HASH = os.environ["TELEGRAM_API_HASH"]
PHONE = os.environ["TELEGRAM_PHONE"]
SESSION_NAME = os.environ.get("SESSION_NAME", "clau_live")

print(f"[login] session={SESSION_NAME} phone={PHONE}")

with Client(
    name=SESSION_NAME,
    api_id=API_ID,
    api_hash=API_HASH,
    phone_number=PHONE,
    workdir=str(ROOT / "poc2_tgcalls"),
) as app:
    me = app.get_me()
    print(f"[login] OK — logueado como @{me.username} (id={me.id})")
    print(f"[login] sesión guardada en poc2_tgcalls/{SESSION_NAME}.session")
