"""
alerts/telegram_bot.py
======================
Telegram webhook server that handles:
  - Inline button callbacks (correct / false_alarm / wrong_label)
  - Follow-up label selection after "wrong_label"
  - Routes everything to the FeedbackAgent

Run as a background process alongside your pipeline:
  python -m alerts.telegram_bot

Or register as a webhook:
  https://api.telegram.org/bot{TOKEN}/setWebhook?url=https://yourserver.com/tg_webhook

Requires: fastapi, uvicorn
  pip install fastapi uvicorn[standard]
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

# Allow running as script
sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from fastapi import FastAPI, Request, Response

from alerts.dispatcher import TelegramAlerter
from db.schema import DB
from feedback.agent import FeedbackAgent

logger = logging.getLogger(__name__)

app = FastAPI(title="Surveillance Bot Webhook")

# ── Globals (initialised at startup) ────────────────────────────────────────
db:       DB             = None
telegram: TelegramAlerter = None
agent:    FeedbackAgent  = None


@app.on_event("startup")
async def startup():
    global db, telegram, agent
    db       = DB()
    token    = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id  = os.environ.get("TELEGRAM_CHAT_ID", "")
    telegram = TelegramAlerter(token, chat_id) if token else None
    agent    = FeedbackAgent(db=db)
    logger.info("[Bot] Webhook server ready.")


# ═══════════════════════════════════════════════════════════════════════════════
# WEBHOOK ENDPOINT
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/tg_webhook")
async def telegram_webhook(request: Request):
    body = await request.json()
    logger.debug(f"[Bot] Incoming: {json.dumps(body)[:200]}")

    # ── Inline button callback ───────────────────────────────────────────────
    callback = body.get("callback_query")
    if callback:
        await handle_callback(callback)
        return Response(content="ok")

    # ── Regular message (e.g., user typing a note) ───────────────────────────
    message = body.get("message")
    if message:
        await handle_message(message)

    return Response(content="ok")


async def handle_callback(callback: dict):
    """Route inline button presses to FeedbackAgent."""
    data      = callback.get("data", "")
    user      = callback.get("from", {}).get("username", "unknown")
    chat_id   = str(callback.get("message", {}).get("chat", {}).get("id", ""))
    msg_id    = str(callback.get("message", {}).get("message_id", ""))

    parts = data.split(":")
    prefix = parts[0] if parts else ""

    # ── Feedback button: fb:{alert_id}:{type} ────────────────────────────────
    if prefix == "fb" and len(parts) == 3:
        alert_id      = int(parts[1])
        feedback_type = parts[2]  # correct | false_alarm | wrong_label

        # Persist feedback
        agent.process_feedback(
            alert_id=alert_id,
            feedback_type=feedback_type,
            reviewer=user,
        )

        # Acknowledge on Telegram
        if telegram:
            telegram.send_feedback_ack(chat_id, msg_id, alert_id, feedback_type)
            if feedback_type == "wrong_label":
                # Send a follow-up crime-type picker
                telegram.send_label_prompt(chat_id, alert_id)

    # ── Label picker: label:{alert_id}:{crime_type} ──────────────────────────
    elif prefix == "label" and len(parts) == 3:
        alert_id    = int(parts[1])
        crime_type  = parts[2]

        agent.process_feedback(
            alert_id=alert_id,
            feedback_type="wrong_label",
            corrected_label=crime_type,
            reviewer=user,
        )

        if telegram:
            telegram._post(
                "sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": f"✅ Label for alert {alert_id} corrected to *{crime_type}*. Training pair saved.",
                    "parse_mode": "Markdown",
                },
            )


async def handle_message(message: dict):
    """Handle plain text messages — currently just logs them."""
    text = message.get("text", "")
    user = message.get("from", {}).get("username", "?")
    logger.info(f"[Bot] Message from @{user}: {text[:100]}")


# ═══════════════════════════════════════════════════════════════════════════════
# HEALTH CHECK
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    if db:
        return {"status": "ok", "db_stats": db.stats()}
    return {"status": "no_db"}


# ═══════════════════════════════════════════════════════════════════════════════
# LONG-POLL FALLBACK (for dev without a public URL)
# ═══════════════════════════════════════════════════════════════════════════════

def run_polling():
    """
    Use Telegram getUpdates long-polling instead of a webhook.
    Useful for local development — no HTTPS required.

    Usage:
        python -m alerts.telegram_bot --poll
    """
    import time
    import requests as req

    token   = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token:
        print("TELEGRAM_BOT_TOKEN not set.")
        return

    global db, telegram, agent
    db       = DB()
    telegram = TelegramAlerter(token, chat_id)
    agent    = FeedbackAgent(db=db)

    offset = 0
    print("[Bot] Starting long-poll loop... (Ctrl+C to stop)")
    while True:
        try:
            resp = req.get(
                f"https://api.telegram.org/bot{token}/getUpdates",
                params={"timeout": 30, "offset": offset},
                timeout=35,
            )
            updates = resp.json().get("result", [])
            for update in updates:
                offset = update["update_id"] + 1
                # Reuse the same async handlers synchronously
                import asyncio
                if "callback_query" in update:
                    asyncio.run(handle_callback(update["callback_query"]))
                elif "message" in update:
                    asyncio.run(handle_message(update["message"]))
        except KeyboardInterrupt:
            print("\n[Bot] Stopped.")
            break
        except Exception as e:
            logger.error(f"[Bot] Poll error: {e}")
            time.sleep(5)


if __name__ == "__main__":
    import sys
    if "--poll" in sys.argv:
        run_polling()
    else:
        uvicorn.run(
            "alerts.telegram_bot:app",
            host="0.0.0.0",
            port=int(os.environ.get("BOT_PORT", "8080")),
            log_level="info",
        )