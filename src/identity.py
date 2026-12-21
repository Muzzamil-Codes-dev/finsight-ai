"""Email challenges and local image CAPTCHA. Never expose the development outbox over HTTP."""

import base64, hashlib, hmac, os, secrets, smtplib, ssl, time
from email.message import EmailMessage
from pathlib import Path
from captcha.image import ImageCaptcha
from fastapi import HTTPException
from src.config import load_env

load_env()
OUTBOX = Path(__file__).resolve().parents[1] / "results/outbox"


def send(address, purpose, code):
    msg = EmailMessage()
    msg["From"] = os.getenv("SMTP_FROM", "finsight@localhost")
    msg["To"] = address
    msg["Subject"] = "FinSight " + (
        "password reset" if purpose == "reset" else "email verification"
    )
    msg.set_content(
        f"Your FinSight code is {code}. It expires in 10 minutes. If you did not request this, ignore this email."
    )
    host = os.getenv("SMTP_HOST")
    if not host:
        OUTBOX.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = OUTBOX / (str(time.time_ns()) + ".eml")
        with os.fdopen(
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as f:
            f.write(msg.as_bytes())
        return
    try:
        port = int(os.getenv("SMTP_PORT", "587"))
        context = ssl.create_default_context()
        with (
            smtplib.SMTP_SSL(host, port, timeout=12, context=context)
            if port == 465
            else smtplib.SMTP(host, port, timeout=12)
        ) as smtp:
            if port != 465:
                smtp.starttls(context=context)
            if os.getenv("SMTP_USER"):
                smtp.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
            smtp.send_message(msg)
    except (OSError, KeyError, ValueError, smtplib.SMTPException) as error:
        raise HTTPException(
            503, "Email delivery failed. Check the server mail settings."
        ) from error


def hash_value(value):
    return hashlib.sha256(value.encode()).hexdigest()


def challenge(db):
    answer = "".join(
        secrets.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(5)
    )
    token = secrets.token_urlsafe(24)
    image = ImageCaptcha(width=215, height=70).generate(answer).read()
    db.execute("DELETE FROM captchas WHERE expires<=?", (time.time(),))
    db.execute(
        "INSERT INTO captchas VALUES(?,?,?)",
        (token, hash_value(token + answer), time.time() + 180),
    )
    return {
        "token": token,
        "image": base64.b64encode(image).decode(),
        "local": not os.getenv("SMTP_HOST"),
    }


def check_image(db, token, answer):
    row = db.execute(
        "DELETE FROM captchas WHERE token=? RETURNING answer,expires", (token,)
    ).fetchone()
    db.commit()
    if (
        not row
        or row[1] <= time.time()
        or not hmac.compare_digest(row[0], hash_value(token + answer.strip().upper()))
    ):
        raise HTTPException(422, "Image code incorrect or expired. Try the new image.")


def issue(db, address, purpose):
    code = str(secrets.randbelow(100000000)).zfill(8)
    key = secrets.token_urlsafe(24)
    db.execute("DELETE FROM codes WHERE expires<=?", (time.time(),))
    existing = db.execute("SELECT 1 FROM emails WHERE email=?", (address,)).fetchone()
    if bool(existing) == (purpose == "reset"):
        db.execute(
            "INSERT OR REPLACE INTO codes VALUES(?,?,?,?,?,?)",
            (address, purpose, key, hash_value(key + code), time.time() + 600, 5),
        )
        send(address, purpose, code)
    return {"ticket": key}


def verify(db, address, purpose, ticket, code):
    row = db.execute(
        "UPDATE codes SET tries=tries-1 WHERE email=? AND purpose=? AND ticket=? AND tries>0 AND expires>? RETURNING digest",
        (address, purpose, ticket, time.time()),
    ).fetchone()
    if not row or not hmac.compare_digest(row[0], hash_value(ticket + code.strip())):
        db.commit()
        raise HTTPException(
            422, "Invalid or expired email code. Request a new code if needed."
        )
    db.execute("DELETE FROM codes WHERE ticket=?", (ticket,))


def policy(password):
    if not (
        12 <= len(password) <= 128
        and any(c.isupper() for c in password)
        and any(c.islower() for c in password)
        and any(c.isdecimal() for c in password)
        and any(not c.isalnum() and not c.isspace() for c in password)
    ):
        raise HTTPException(
            422,
            "Use 12–128 characters with uppercase, lowercase, a number and a symbol.",
        )
