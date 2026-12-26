from __future__ import annotations

import json
import os
import re
import secrets
from contextlib import asynccontextmanager
from xml.sax.saxutils import escape

from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

load_dotenv()

from engine.game import TranscriptLine, apply_turn_rules
from engine.llm import extract_metrics, generate_investor_reply
from engine.security import hash_caller, validate_twilio_http, validate_twilio_ws
from engine.storage import (
    create_or_get_session,
    get_report_by_code,
    get_report_by_token,
    init_db,
    save_session,
)

UI_SOCKETS: dict[str, set[WebSocket]] = {}

ACCEPT_RE = re.compile(r"\b(deal|we accept|i accept|you have a deal|sign me up)\b", re.I)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Brutal Pitch Coach API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "*")],  # На проде сузь до домена Vercel
    allow_methods=["*"],
    allow_headers=["*"],
)


def _public_host() -> str:
    return os.getenv("PUBLIC_WSS_HOST", "").strip().removeprefix("https://").removeprefix("http://").strip("/")


async def broadcast_ui(token: str) -> None:
    sockets = UI_SOCKETS.get(token)
    if not sockets:
        return
    report = get_report_by_token(token)
    if not report:
        return
    payload = json.dumps(report)
    dead: list[WebSocket] = []
    for ws in sockets:
        try:
            await ws.send_text(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        sockets.discard(ws)


@app.get("/health")
async def health() -> dict[str, str]:
    """Проверка живости для Railway / Render / Fly.io."""
    return {"status": "ok"}


@app.post("/api/session")
async def create_session() -> dict[str, str]:
    """Фронтенд создаёт сессию и получает token + 4-значный код отчёта."""
    token = secrets.token_hex(3).upper()
    code, _ = create_or_get_session(token)
    return {"session_token": token, "report_code": code}


@app.get("/api/report/{code}")
async def get_report(code: str) -> Response:
    """Доступ к отчёту по 4-значному коду (без SMS и без номеров телефонов)."""
    report = get_report_by_code(code)
    if not report:
        return JSONResponse({"error": "Report not found"}, status_code=404)
    return JSONResponse(report)


@app.post("/twiml")
async def twiml_webhook(request: Request) -> Response:
    form = await request.form()
    params = {k: str(v) for k, v in form.items()}

    host = _public_host()
    query = f"?{request.url.query}" if request.url.query else ""
    public_url = f"https://{host}{request.url.path}{query}" if host else str(request.url)
    sig = request.headers.get("X-Twilio-Signature", "")

    if not validate_twilio_http(public_url, params, sig):
        print(f"[SECURITY] Invalid X-Twilio-Signature for {public_url}")
        return Response(content="Forbidden", status_code=403)

    token = (request.query_params.get("token") or secrets.token_hex(3)).upper()
    caller_hash = hash_caller(params.get("From", ""))
    _, state = create_or_get_session(token, caller_hash=caller_hash)

    if state.last_memory_summary:
        greeting = (
            "You are back. Same rule, two minutes. Did you fix your numbers this time? "
            "Give me price and churn."
        )
    else:
        greeting = (
            "I have two minutes before my next board call. Skip the vision. "
            "What do you sell, and what does it cost?"
        )

    ws_url = escape(f"wss://{host}/ws/twilio/{token}")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <ConversationRelay url="{ws_url}" welcomeGreeting="{escape(greeting)}">
      <Parameter name="session_token" value="{escape(token)}" />
    </ConversationRelay>
  </Connect>
</Response>"""
    return Response(content=xml, media_type="application/xml")


@app.websocket("/ws/ui/{token}")
async def ui_socket(ws: WebSocket, token: str) -> None:
    key = token.upper()
    await ws.accept()
    UI_SOCKETS.setdefault(key, set()).add(ws)
    report = get_report_by_token(key)
    if report:
        await ws.send_text(json.dumps(report))
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        UI_SOCKETS.get(key, set()).discard(ws)


@app.websocket("/ws/twilio/{token}")
async def twilio_socket(ws: WebSocket, token: str) -> None:
    key = token.upper()
    host = _public_host()
    ws_url = f"wss://{host}/ws/twilio/{key}" if host else str(ws.url)
    sig = ws.headers.get("X-Twilio-Signature", "")

    if not validate_twilio_ws(ws_url, sig):
        print(f"[SECURITY] Rejected WS with invalid signature for {ws_url}")
        await ws.close(code=1008)
        return

    await ws.accept()
    report_code, state = create_or_get_session(key)
    print(f"[TWILIO] Connected session={key} code={report_code}")

    try:
        while True:
            raw = await ws.receive_text()
            print(f"[TWILIO RAW] {raw}")  # Контроль partial-транскриптов для перебиваний
            msg = json.loads(raw)
            event_type = msg.get("type")

            if event_type == "prompt":
                voice_text = msg.get("voicePrompt", "").strip()
                if not msg.get("last", True):
                    print(f"[PARTIAL] {voice_text}")
                    continue
                if not voice_text:
                    continue

                if state.stage == "TERM_SHEET" and ACCEPT_RE.search(voice_text):
                    state.transcript.append(TranscriptLine(speaker="founder", text=voice_text))
                    state.stage = "CLOSED"
                    state.outcome = "DEAL_ACCEPTED"
                    turn_events: dict[str, object] = {
                        "new_contradictions": [],
                        "cliches": [],
                        "admitted_unknown": False,
                        "stage": state.stage,
                        "conviction": state.conviction,
                    }
                else:
                    metrics = await extract_metrics(voice_text, state.deal)
                    turn_events = apply_turn_rules(state, voice_text, metrics)

                reply = await generate_investor_reply(state, turn_events, report_code)
                state.transcript.append(TranscriptLine(speaker="investor", text=reply))
                save_session(state)

                await ws.send_text(json.dumps({"type": "text", "token": reply, "last": True}))
                await broadcast_ui(key)

                if state.stage == "CLOSED":
                    await ws.send_text(json.dumps({"type": "end"}))

            elif event_type == "interrupt":
                print("[TWILIO] User interrupted agent.")

    except WebSocketDisconnect:
        print(f"[TWILIO] Disconnected session={key}")
        save_session(state)
        await broadcast_ui(key)