# PoC 2 — clau-live en voice chat de Telegram

Userbot PyRogram + py-tgcalls que se une a un voice chat de grupo TG y hace de bridge
audio bidireccional con Gemini Live API.

## Estado

**Código completo, NO testeado** (requiere login TG interactivo + grupo + voice chat).

## Setup (Carlos lo corre cuando vuelva)

### 1. Cuenta TG dedicada

`pytgcalls` requiere una **cuenta de usuario** (no bot). Opciones:

- **SIM nueva prepaga** (recomendado): activá un chip, registrá TG, anotá `+54XXX...`
- **Reusar AI-Home** (`+5492215922707`): rompe e2e-tests porque PyRogram crea su propia
  sesión `.session`. Mitigable corriendo solo cuando e2e-tests no está activo.

### 2. Credenciales

Editá `../.env`:

```
TELEGRAM_API_ID=tu-api-id          # de https://my.telegram.org/auth?to=apps
TELEGRAM_API_HASH=tu-api-hash      # idem
TELEGRAM_PHONE=+54...         # número de la cuenta nueva (o AI-Home)
SESSION_NAME=clau_live        # nombre del archivo .session que se crea
```

### 3. Instalar deps PoC 2

```bash
cd labs/clau-live
.venv/bin/pip install -r requirements-poc2.txt
```

`pytgcalls` compila código nativo, puede tardar 1-2 min.

### 4. Crear grupo de testing en TG

En tu cuenta personal:
1. Crear grupo nuevo "clau-live test"
2. Agregar a la cuenta de clau-live (la del paso 1) como miembro
3. **Importante**: el grupo debe ser **regular (no canal)**, py-tgcalls no joinea canales sin admin.

### 5. Login inicial (interactivo, una vez)

```bash
.venv/bin/python poc2_tgcalls/login.py
```

Pide código SMS, lo metés, queda guardado `clau_live.session`.

### 6. Levantar el bridge

```bash
.venv/bin/python poc2_tgcalls/bridge.py
```

clau-live queda online esperando que vos inicies un voice chat en el grupo.
Cuando lo iniciás, se une automáticamente.

## Arquitectura

```
        ┌─ TG voice chat ─────┐
        │ (PCM 48kHz mono)    │
        ▼                     │
   pytgcalls.AudioPiped       │
        │                     │
   (resample 48k→16k)         │
        │                     │
   Gemini Live WS ────────────┘
   (in: PCM 16k, out: PCM 24k)
        │
   (resample 24k→48k)
        │
   pytgcalls.input_stream
        │
        ▼
   TG voice chat
```

## Bloqueantes conocidos / TODOs

- `pytgcalls 2.x` cambió API respecto a 1.x. Validar imports cuando se instale.
- Test sample rate: confirmar que py-tgcalls realmente entrega 48kHz mono (algunas
  versiones entregan 48k stereo).
- Echo cancellation: si vos hablás con clau usando el mismo dispositivo, vas a tener
  feedback. Usar auriculares o cuenta TG separada en otro device.
