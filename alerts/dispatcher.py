"""
alerts/dispatcher.py
====================
Multi-channel alert dispatcher for CCTV surveillance.

Channel priority:
  1. Telegram  — primary: photo + anomaly card + inline feedback buttons
  2. Email      — full JSON audit report (SendGrid / SMTP fallback)
  3. SMS        — escalation only for score=3 (Twilio)

Environment variables (put in .env):
  TELEGRAM_BOT_TOKEN     — from @BotFather
  TELEGRAM_CHAT_ID       — group/channel/DM where alerts go
  SENDGRID_API_KEY       — or leave blank to use SMTP
  SMTP_HOST / SMTP_PORT / SMTP_USER / SMTP_PASS  — fallback email
  ALERT_EMAIL_TO         — comma-separated recipient list
  ALERT_EMAIL_FROM       — sender address
  TWILIO_ACCOUNT_SID     — Twilio credentials for SMS
  TWILIO_AUTH_TOKEN
  TWILIO_FROM_NUMBER     — your Twilio phone number
  ALERT_SMS_TO           — comma-separated E.164 phone numbers (+65XXXXXXXX)
"""

from __future__ import annotations

import io
import json
import logging
import os
import smtplib
import textwrap
from datetime import datetime
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Optional

import requests
from PIL import Image

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

SCORE_EMOJI = {0: "✅", 1: "🟡", 2: "⚠️", 3: "🚨"}
SCORE_LABEL = {0: "Normal", 1: "Slightly unusual", 2: "Suspicious", 3: "HIGH ANOMALY"}

def _score_header(score: int) -> str:
    return f"{SCORE_EMOJI.get(score,'❓')} *{SCORE_LABEL.get(score,'Unknown')}* (score {score}/3)"

def _pil_to_bytes(img: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()

def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. TELEGRAM ALERT (primary)
# ═══════════════════════════════════════════════════════════════════════════════

class TelegramAlerter:
    """
    Sends a photo (best frame) + structured caption + inline feedback buttons.
    The callback_data encodes alert_id so the bot can route feedback to DB.

    Inline keyboard:
      [✓ Correct]  [✗ False alarm]  [✎ Wrong label]
    """

    BASE = "https://api.telegram.org/bot{token}/{method}"

    def __init__(self, token: str, chat_id: str):
        self.token   = token
        self.chat_id = chat_id

    def _url(self, method: str) -> str:
        return self.BASE.format(token=self.token, method=method)

    def _post(self, method: str, **kwargs) -> dict:
        resp = requests.post(self._url(method), timeout=30, **kwargs)
        resp.raise_for_status()
        return resp.json()

    # ── Build caption ────────────────────────────────────────────────────────

    @staticmethod
    def _caption(
        alert_id: int,
        video_path: str,
        burst_start: float,
        burst_end: float,
        anomaly_score: int,
        crime_type: str,
        confidence: str,
        justification: str,
        video_summary: str,
        n_bursts: int = 1,
    ) -> str:
        header = _score_header(anomaly_score)
        ts     = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        fname  = Path(video_path).name

        lines = [
            header,
            "",
            f"🎥 *File:* `{fname}`",
            f"⏱ *Window:* {burst_start:.1f}s → {burst_end:.1f}s",
            f"🔍 *Crime type:* {crime_type}",
            f"📊 *Confidence:* {confidence}",
            f"💬 *Summary:* {video_summary[:200]}{'…' if len(video_summary)>200 else ''}",
            f"📝 *Justification:* {justification[:150]}{'…' if len(justification)>150 else ''}",
            f"⚡ *Bursts:* {n_bursts}",
            f"🕐 *Generated:* {ts}",
            f"🆔 Alert ID: `{alert_id}`",
        ]
        return "\n".join(lines)

    # ── Inline keyboard ──────────────────────────────────────────────────────

    @staticmethod
    def _keyboard(alert_id: int) -> dict:
        return {
            "inline_keyboard": [
                [
                    {
                        "text": "✓ Correct",
                        "callback_data": f"fb:{alert_id}:correct",
                    },
                    {
                        "text": "✗ False alarm",
                        "callback_data": f"fb:{alert_id}:false_alarm",
                    },
                    {
                        "text": "✎ Wrong label",
                        "callback_data": f"fb:{alert_id}:wrong_label",
                    },
                ]
            ]
        }

    # ── Public API ───────────────────────────────────────────────────────────

    def send_alert(
        self,
        alert_id: int,
        best_frame: Optional[Image.Image],
        video_path: str,
        burst_start: float,
        burst_end: float,
        anomaly_score: int,
        crime_type: str,
        confidence: str,
        justification: str,
        video_summary: str,
        n_bursts: int = 1,
    ) -> tuple[Optional[str], Optional[str]]:
        """
        Send the alert. Returns (message_id, chat_id) for later reference.
        """
        caption = self._caption(
            alert_id, video_path, burst_start, burst_end,
            anomaly_score, crime_type, confidence, justification,
            video_summary, n_bursts,
        )
        keyboard = self._keyboard(alert_id)

        try:
            if best_frame is not None:
                img_bytes = _pil_to_bytes(best_frame)
                resp = self._post(
                    "sendPhoto",
                    data={
                        "chat_id": self.chat_id,
                        "caption": caption,
                        "parse_mode": "Markdown",
                        "reply_markup": json.dumps(keyboard),
                    },
                    files={"photo": ("frame.jpg", img_bytes, "image/jpeg")},
                )
            else:
                resp = self._post(
                    "sendMessage",
                    json={
                        "chat_id": self.chat_id,
                        "text": caption,
                        "parse_mode": "Markdown",
                        "reply_markup": keyboard,
                    },
                )

            result = resp.get("result", {})
            msg_id = str(result.get("message_id", ""))
            chat_id = str(result.get("chat", {}).get("id", self.chat_id))
            logger.info(f"[Telegram] Alert {alert_id} sent → msg_id={msg_id}")
            return msg_id, chat_id

        except Exception as e:
            logger.error(f"[Telegram] Failed to send alert {alert_id}: {e}")
            return None, None

    def send_feedback_ack(self, chat_id: str, msg_id: str, alert_id: int, feedback_type: str):
        """Edit the original message to show feedback was received."""
        ack_map = {
            "correct": "✅ Marked as *correct*. Training pair saved.",
            "false_alarm": "❌ Marked as *false alarm*. Pattern logged.",
            "wrong_label": "✏️ *Wrong label* recorded. Please reply with the correct crime type.",
        }
        text = ack_map.get(feedback_type, "Feedback received.")
        try:
            self._post(
                "editMessageReplyMarkup",
                json={
                    "chat_id": chat_id,
                    "message_id": msg_id,
                    "reply_markup": json.dumps({"inline_keyboard": []}),
                },
            )
            self._post(
                "sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": f"*Alert {alert_id}* — {text}",
                    "parse_mode": "Markdown",
                },
            )
        except Exception as e:
            logger.error(f"[Telegram] Feedback ack failed: {e}")

    def send_label_prompt(self, chat_id: str, alert_id: int) -> None:
        """Ask user to pick correct crime type via inline buttons."""
        crime_types = [
            "Abuse", "Arrest", "Arson", "Assault", "Burglary",
            "Explosion", "Fighting", "RoadAccident", "Robbery",
            "Shooting", "Shoplifting", "Stealing", "Vandalism",
        ]
        # Build rows of 3
        rows = []
        for i in range(0, len(crime_types), 3):
            chunk = crime_types[i:i+3]
            rows.append([
                {"text": ct, "callback_data": f"label:{alert_id}:{ct}"}
                for ct in chunk
            ])
        try:
            self._post(
                "sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": f"*Alert {alert_id}* — What is the correct crime type?",
                    "parse_mode": "Markdown",
                    "reply_markup": json.dumps({"inline_keyboard": rows}),
                },
            )
        except Exception as e:
            logger.error(f"[Telegram] Label prompt failed: {e}")

    def send_weekly_digest(self, stats: dict) -> None:
        """Send a weekly performance digest to the channel."""
        text = textwrap.dedent(f"""
        📊 *Weekly Surveillance Digest*

        Total alerts     : {stats.get('total_alerts',0)}
        Feedback received: {stats.get('total_feedback',0)}
        False alarm rate : {stats.get('false_alarm_rate_7d',0):.1%}
        Training pairs   : {stats.get('pending_training_pairs',0)} pending
        LoRA runs done   : {stats.get('lora_runs_completed',0)}
        Prompt versions  : {stats.get('prompt_versions',0)}
        """).strip()
        try:
            self._post(
                "sendMessage",
                json={"chat_id": self.chat_id, "text": text, "parse_mode": "Markdown"},
            )
        except Exception as e:
            logger.error(f"[Telegram] Digest failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. EMAIL ALERT (full audit report)
# ═══════════════════════════════════════════════════════════════════════════════

class EmailAlerter:
    """
    Sends a structured HTML email with the full JSON payload attached.
    Tries SendGrid first; falls back to SMTP.
    """

    def __init__(
        self,
        sendgrid_key: str = "",
        smtp_host: str = "smtp.gmail.com",
        smtp_port: int = 587,
        smtp_user: str = "",
        smtp_pass: str = "",
        from_addr: str = "",
        to_addrs: list[str] = None,
    ):
        self.sendgrid_key = sendgrid_key
        self.smtp_host    = smtp_host
        self.smtp_port    = smtp_port
        self.smtp_user    = smtp_user
        self.smtp_pass    = smtp_pass
        self.from_addr    = from_addr
        self.to_addrs     = to_addrs or []

    @staticmethod
    def _html_body(
        alert_id: int,
        video_path: str,
        anomaly_score: int,
        crime_type: str,
        confidence: str,
        video_summary: str,
        important_events: list[dict],
        burst_start: float,
        burst_end: float,
    ) -> str:
        emoji = SCORE_EMOJI.get(anomaly_score, "❓")
        label = SCORE_LABEL.get(anomaly_score, "Unknown")
        ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

        events_html = "".join(
            f"<tr><td>{e.get('time','?')}</td>"
            f"<td>{e.get('severity','')}</td>"
            f"<td>{e.get('event','')}</td></tr>"
            for e in (important_events or [])
        )

        return f"""
        <html><body style="font-family:monospace;background:#0f0f0f;color:#e0e0e0;padding:24px">
        <h2 style="color:#ff4444">{emoji} Surveillance Alert #{alert_id}</h2>
        <table style="border-collapse:collapse;width:100%">
          <tr><td style="padding:4px;color:#aaa">Generated</td><td>{ts}</td></tr>
          <tr><td style="padding:4px;color:#aaa">File</td><td>{video_path}</td></tr>
          <tr><td style="padding:4px;color:#aaa">Window</td><td>{burst_start:.1f}s → {burst_end:.1f}s</td></tr>
          <tr><td style="padding:4px;color:#aaa">Score</td><td style="color:#ff4444"><b>{anomaly_score}/3 — {label}</b></td></tr>
          <tr><td style="padding:4px;color:#aaa">Crime type</td><td><b>{crime_type}</b></td></tr>
          <tr><td style="padding:4px;color:#aaa">Confidence</td><td>{confidence}</td></tr>
        </table>
        <hr style="border-color:#333;margin:16px 0">
        <h3 style="color:#aaa">Summary</h3>
        <p>{video_summary}</p>
        {"<h3 style='color:#aaa'>Important Events</h3><table style='border-collapse:collapse;width:100%'><tr style='color:#888'><th>Time</th><th>Severity</th><th>Event</th></tr>" + events_html + "</table>" if events_html else ""}
        <hr style="border-color:#333;margin:16px 0">
        <p style="color:#555;font-size:11px">Full JSON payload attached. Reply to provide feedback.</p>
        </body></html>
        """

    def send_alert(
        self,
        alert_id: int,
        video_path: str,
        anomaly_score: int,
        crime_type: str,
        confidence: str,
        video_summary: str,
        important_events: list[dict],
        full_payload: dict,
        burst_start: float,
        burst_end: float,
    ) -> bool:
        subject = (
            f"[ALERT-{anomaly_score}] {crime_type} detected — "
            f"{Path(video_path).name} @ {burst_start:.1f}s"
        )
        html = self._html_body(
            alert_id, video_path, anomaly_score, crime_type,
            confidence, video_summary, important_events, burst_start, burst_end,
        )

        if self.sendgrid_key:
            return self._send_sendgrid(subject, html, full_payload, alert_id)
        elif self.smtp_user:
            return self._send_smtp(subject, html, full_payload, alert_id)
        else:
            logger.warning("[Email] No credentials configured — skipping.")
            return False

    def _build_mime(self, subject: str, html: str, payload: dict, alert_id: int) -> MIMEMultipart:
        msg = MIMEMultipart("mixed")
        msg["Subject"] = subject
        msg["From"]    = self.from_addr
        msg["To"]      = ", ".join(self.to_addrs)
        msg.attach(MIMEText(html, "html"))

        json_bytes = json.dumps(payload, indent=2).encode()
        attach = MIMEApplication(json_bytes, _subtype="json")
        attach.add_header("Content-Disposition", "attachment", filename=f"alert_{alert_id}.json")
        msg.attach(attach)
        return msg

    def _send_smtp(self, subject: str, html: str, payload: dict, alert_id: int) -> bool:
        try:
            msg = self._build_mime(subject, html, payload, alert_id)
            with smtplib.SMTP(self.smtp_host, self.smtp_port) as s:
                s.starttls()
                s.login(self.smtp_user, self.smtp_pass)
                s.sendmail(self.from_addr, self.to_addrs, msg.as_string())
            logger.info(f"[Email/SMTP] Alert {alert_id} sent.")
            return True
        except Exception as e:
            logger.error(f"[Email/SMTP] Failed: {e}")
            return False

    def _send_sendgrid(self, subject: str, html: str, payload: dict, alert_id: int) -> bool:
        try:
            import base64
            json_b64 = base64.b64encode(json.dumps(payload, indent=2).encode()).decode()
            body = {
                "personalizations": [{"to": [{"email": a} for a in self.to_addrs]}],
                "from": {"email": self.from_addr},
                "subject": subject,
                "content": [{"type": "text/html", "value": html}],
                "attachments": [{
                    "content": json_b64,
                    "type": "application/json",
                    "filename": f"alert_{alert_id}.json",
                }],
            }
            resp = requests.post(
                "https://api.sendgrid.com/v3/mail/send",
                headers={"Authorization": f"Bearer {self.sendgrid_key}"},
                json=body,
                timeout=15,
            )
            resp.raise_for_status()
            logger.info(f"[Email/SendGrid] Alert {alert_id} sent.")
            return True
        except Exception as e:
            logger.error(f"[Email/SendGrid] Failed: {e}")
            return False


# ═══════════════════════════════════════════════════════════════════════════════
# 3. SMS ALERT (escalation — score=3 only)
# ═══════════════════════════════════════════════════════════════════════════════

class SMSAlerter:
    """Twilio SMS for score=3 escalation."""

    def __init__(self, account_sid: str, auth_token: str, from_number: str, to_numbers: list[str]):
        self.account_sid = account_sid
        self.auth_token  = auth_token
        self.from_number = from_number
        self.to_numbers  = to_numbers

    def send_alert(
        self,
        alert_id: int,
        video_path: str,
        crime_type: str,
        burst_start: float,
        anomaly_score: int,
    ) -> bool:
        if anomaly_score < 3:
            return False  # SMS only for highest severity

        body = (
            f"🚨 CCTV ALERT #{alert_id}\n"
            f"{crime_type} detected\n"
            f"File: {Path(video_path).name}\n"
            f"Time: {burst_start:.1f}s\n"
            f"Score: {anomaly_score}/3\n"
            f"Check Telegram for details."
        )

        success = True
        for number in self.to_numbers:
            try:
                url = f"https://api.twilio.com/2010-04-01/Accounts/{self.account_sid}/Messages.json"
                resp = requests.post(
                    url,
                    auth=(self.account_sid, self.auth_token),
                    data={"From": self.from_number, "To": number, "Body": body},
                    timeout=15,
                )
                resp.raise_for_status()
                logger.info(f"[SMS] Alert {alert_id} sent to {number}")
            except Exception as e:
                logger.error(f"[SMS] Failed for {number}: {e}")
                success = False
        return success


# ═══════════════════════════════════════════════════════════════════════════════
# DISPATCHER — orchestrates all channels
# ═══════════════════════════════════════════════════════════════════════════════

class AlertDispatcher:
    """
    Single entry point for sending alerts across all channels.
    Channel selection:
      - Telegram: always (if configured)
      - Email:    anomaly_score >= 2 (if configured)
      - SMS:      anomaly_score == 3 (if configured)
    """

    def __init__(
        self,
        telegram: Optional[TelegramAlerter] = None,
        email: Optional[EmailAlerter] = None,
        sms: Optional[SMSAlerter] = None,
        min_score_telegram: int = 2,
        min_score_email: int = 2,
        min_score_sms: int = 3,
    ):
        self.telegram = telegram
        self.email    = email
        self.sms      = sms
        self.min_score_telegram = min_score_telegram
        self.min_score_email    = min_score_email
        self.min_score_sms      = min_score_sms

    @classmethod
    def from_env(cls) -> "AlertDispatcher":
        """Build a dispatcher from environment variables."""
        tg_token   = _env("TELEGRAM_BOT_TOKEN")
        tg_chat    = _env("TELEGRAM_CHAT_ID")
        telegram   = TelegramAlerter(tg_token, tg_chat) if tg_token and tg_chat else None

        sg_key     = _env("SENDGRID_API_KEY")
        smtp_host  = _env("SMTP_HOST", "smtp.gmail.com")
        email_to   = [e.strip() for e in _env("ALERT_EMAIL_TO").split(",") if e.strip()]
        email_from = _env("ALERT_EMAIL_FROM")
        email = EmailAlerter(
            sendgrid_key=sg_key,
            smtp_host=smtp_host,
            smtp_port=int(_env("SMTP_PORT", "587")),
            smtp_user=_env("SMTP_USER"),
            smtp_pass=_env("SMTP_PASS"),
            from_addr=email_from,
            to_addrs=email_to,
        ) if (sg_key or _env("SMTP_USER")) and email_to else None

        tw_sid     = _env("TWILIO_ACCOUNT_SID")
        tw_token   = _env("TWILIO_AUTH_TOKEN")
        tw_from    = _env("TWILIO_FROM_NUMBER")
        sms_to     = [n.strip() for n in _env("ALERT_SMS_TO").split(",") if n.strip()]
        sms = SMSAlerter(tw_sid, tw_token, tw_from, sms_to) if tw_sid and sms_to else None

        return cls(telegram=telegram, email=email, sms=sms)

    def dispatch(
        self,
        alert_id: int,
        best_frame: Optional[Image.Image],
        video_path: str,
        burst_start: float,
        burst_end: float,
        anomaly_score: int,
        crime_type: str,
        confidence: str,
        justification: str,
        video_summary: str,
        important_events: list[dict],
        full_payload: dict,
        n_bursts: int = 1,
    ) -> dict:
        """
        Fire alerts on all appropriate channels.
        Returns a dict with channel statuses and Telegram message metadata.
        """
        result = {
            "telegram_msg_id": None,
            "telegram_chat_id": None,
            "channels_sent": [],
        }

        # ── Telegram ──────────────────────────────────────────────────────
        if self.telegram and anomaly_score >= self.min_score_telegram:
            msg_id, chat_id = self.telegram.send_alert(
                alert_id=alert_id,
                best_frame=best_frame,
                video_path=video_path,
                burst_start=burst_start,
                burst_end=burst_end,
                anomaly_score=anomaly_score,
                crime_type=crime_type,
                confidence=confidence,
                justification=justification,
                video_summary=video_summary,
                n_bursts=n_bursts,
            )
            if msg_id:
                result["telegram_msg_id"]  = msg_id
                result["telegram_chat_id"] = chat_id
                result["channels_sent"].append("telegram")

        # ── Email ─────────────────────────────────────────────────────────
        if self.email and anomaly_score >= self.min_score_email:
            ok = self.email.send_alert(
                alert_id=alert_id,
                video_path=video_path,
                anomaly_score=anomaly_score,
                crime_type=crime_type,
                confidence=confidence,
                video_summary=video_summary,
                important_events=important_events,
                full_payload=full_payload,
                burst_start=burst_start,
                burst_end=burst_end,
            )
            if ok:
                result["channels_sent"].append("email")

        # ── SMS ───────────────────────────────────────────────────────────
        if self.sms and anomaly_score >= self.min_score_sms:
            ok = self.sms.send_alert(
                alert_id=alert_id,
                video_path=video_path,
                crime_type=crime_type,
                burst_start=burst_start,
                anomaly_score=anomaly_score,
            )
            if ok:
                result["channels_sent"].append("sms")

        return result