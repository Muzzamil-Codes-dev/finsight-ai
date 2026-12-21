"""Local account store. Only a report explicitly shared by its owner is readable by link."""

import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from src import identity
from pydantic import EmailStr, BaseModel, Field, SecretStr

DB = Path(__file__).resolve().parents[1] / "results/private.sqlite3"
COOKIE = "finsight_session"
LIFE = 7 * 86400


def connection():
    with closing(sqlite3.connect(DB, timeout=8, check_same_thread=False)) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
        CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY,name TEXT UNIQUE,salt BLOB,password BLOB);
        CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY,owner INTEGER,expires INTEGER);
        CREATE TABLE IF NOT EXISTS items(id INTEGER PRIMARY KEY AUTOINCREMENT,owner INTEGER,kind TEXT,title TEXT,body TEXT,created INTEGER,link TEXT UNIQUE);
        CREATE INDEX IF NOT EXISTS by_owner ON items(owner,kind);
        CREATE TABLE IF NOT EXISTS emails(owner INTEGER PRIMARY KEY,email TEXT UNIQUE);
        CREATE TABLE IF NOT EXISTS captchas(token TEXT PRIMARY KEY,answer TEXT,expires REAL);
        CREATE TABLE IF NOT EXISTS codes(email TEXT,purpose TEXT,ticket TEXT UNIQUE,digest TEXT,expires REAL,tries INTEGER,PRIMARY KEY(email,purpose));
        CREATE TABLE IF NOT EXISTS attempts(ip TEXT,at INTEGER);
        """)
        with db:
            yield db


def guard(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if request.method != "GET" and request.headers.get("x-finsight") != "1":
        raise HTTPException(403, "Use the FinSight app")


router = APIRouter(prefix="/api/account", dependencies=[Depends(guard)])


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def current(request: Request, db=Depends(connection)):
    return db.execute(
        "SELECT id,name FROM users JOIN sessions ON users.id=sessions.owner WHERE token=? AND expires>?",
        (digest(request.cookies.get(COOKIE, "")), time.time()),
    ).fetchone()


def owner(user=Depends(current)):
    if not user:
        raise HTTPException(401, "Sign in again to access your library.")
    return user["id"]


class Challenge(BaseModel):
    token: str = Field(default="", max_length=64)
    answer: str = Field(default="", max_length=20)


class Mail(Challenge):
    email: EmailStr
    purpose: Literal["register", "reset"]


class Credentials(Challenge):
    name: str = Field(default="", pattern=r"^[A-Za-z0-9_-]{3,32}$")
    password: SecretStr = Field(min_length=12, max_length=128)
    email: EmailStr | None = None
    ticket: str = Field(default="", max_length=64)
    code: str = Field(default="", max_length=12)


def limit(request, db):
    ip = request.client.host if request.client else "local"
    now = int(time.time())
    db.execute("DELETE FROM attempts WHERE at<?", (now - 300,))
    if (
        db.execute("SELECT count(*) FROM attempts WHERE ip=?", (ip,)).fetchone()[0]
        >= 20
    ):
        raise HTTPException(429, "Try again in five minutes.")
    db.execute("INSERT INTO attempts VALUES(?,?)", (ip, now))
    db.commit()


@router.get("/captcha")
def captcha(db=Depends(connection)):
    return identity.challenge(db)


@router.get("/available")
def available(name: str, db=Depends(connection)):
    return {
        "available": not bool(
            db.execute("SELECT 1 FROM users WHERE name=?", (name.lower(),)).fetchone()
        )
    }


@router.post("/code")
def code(data: Mail, request: Request, db=Depends(connection)):
    limit(request, db)
    identity.check_image(db, data.token, data.answer)
    return identity.issue(db, data.email.lower(), data.purpose)


@router.post("/auth/{action}")
def login(
    action: Literal["register", "login", "reset"],
    data: Credentials,
    request: Request,
    response: Response,
    db=Depends(connection),
):
    limit(request, db)
    if action == "login":
        identity.check_image(db, data.token, data.answer)
    else:
        identity.policy(data.password.get_secret_value())
        if not data.email:
            raise HTTPException(422, "Email required.")
        identity.verify(db, data.email.lower(), action, data.ticket, data.code)
    if action != "reset" and not data.name:
        raise HTTPException(422, "Username required.")
    name = data.name.lower()
    row = db.execute("SELECT * FROM users WHERE name=?", (name,)).fetchone()
    salt = row["salt"] if row and action == "login" else secrets.token_bytes(16)
    key = hashlib.scrypt(
        data.password.get_secret_value().encode(),
        salt=salt,
        n=2**17,
        r=8,
        p=1,
        maxmem=256 * 1024**2,
    )
    if action == "reset":
        uid = db.execute(
            "SELECT owner FROM emails WHERE email=?", (data.email.lower(),)
        ).fetchone()[0]
        db.execute("UPDATE users SET salt=?,password=? WHERE id=?", (salt, key, uid))
        db.execute("DELETE FROM sessions WHERE owner=?", (uid,))
        return {"reset": True}
    if action == "register":
        try:
            uid = db.execute(
                "INSERT INTO users(name,salt,password) VALUES(?,?,?)", (name, salt, key)
            ).lastrowid
            db.execute("INSERT INTO emails VALUES(?,?)", (uid, data.email.lower()))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "Choose another username.")
    else:
        if not row or not hmac.compare_digest(key, row["password"]):
            raise HTTPException(401, "Incorrect username or password.")
        uid = row["id"]
    now = int(time.time())
    token = secrets.token_urlsafe(32)
    db.execute(
        "DELETE FROM sessions WHERE expires<=? OR token=?",
        (now, digest(request.cookies.get(COOKIE, ""))),
    )
    db.execute("INSERT INTO sessions VALUES(?,?,?)", (digest(token), uid, now + LIFE))
    response.set_cookie(
        COOKIE,
        token,
        max_age=LIFE,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
        path="/api/account",
    )
    return {"name": name}


@router.post("/logout")
def logout(request: Request, response: Response, db=Depends(connection)):
    db.execute(
        "DELETE FROM sessions WHERE token=?", (digest(request.cookies.get(COOKIE, "")),)
    )
    response.delete_cookie(COOKIE, path="/api/account")
    return {}


@router.get("")
def library(user=Depends(current), db=Depends(connection)):
    if not user:
        return {"name": None, "items": []}
    rows = db.execute(
        """SELECT id,kind,title,created,link,CASE WHEN kind='workspace' THEN body END AS workspace FROM items WHERE owner=? ORDER BY id DESC""",
        (user["id"],),
    )
    items = [dict(r) for r in rows]
    from src.config import load_config

    symbols = load_config().data.tickers
    for item in items:
        if item["workspace"]:
            v = json.loads(item["workspace"])
            v["watch"] = [x for x in v["watch"] if x in symbols] or symbols
            if v["symbol"] not in symbols:
                v["symbol"] = v["watch"][0]
            item["workspace"] = json.dumps(v)
    return {
        "name": user["name"],
        "items": items,
        "verified": bool(
            db.execute("SELECT 1 FROM emails WHERE owner=?", (user["id"],)).fetchone()
        ),
    }


@router.post("/attach")
def attach(data: dict[str, str], uid=Depends(owner), db=Depends(connection)):
    email = data["email"].strip().lower()
    identity.verify(db, email, "register", data["ticket"], data["code"])
    try:
        db.execute("INSERT INTO emails VALUES(?,?)", (uid, email))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Email already linked.")
    return {}


class Workspace(BaseModel):
    title: str = Field(min_length=1, max_length=80)
    symbol: str
    model: str
    watch: list[str] = Field(min_length=1, max_length=30)
    notes: str = Field(max_length=4000)


def insert(db, uid, kind, title, value):
    return {
        "id": db.execute(
            "INSERT INTO items(owner,kind,title,body,created) VALUES(?,?,?,?,?)",
            (uid, kind, title, json.dumps(value, allow_nan=False), int(time.time())),
        ).lastrowid
    }


@router.post("/workspace")
def workspace(data: Workspace, uid=Depends(owner), db=Depends(connection)):
    from src.api import FILE

    stocks = json.loads(FILE.read_text())
    if not set(data.watch) <= stocks.keys() or data.model not in stocks.get(
        data.symbol, {}
    ).get("models", {}):
        raise HTTPException(422, "Unknown stock or model.")
    return insert(db, uid, "workspace", data.title, data.model_dump())


class Experiment(BaseModel):
    model: Literal["lightgbm", "random_forest", "logistic_regression"]
    cost: float = Field(ge=0, le=100)
    kind: Literal[
        "pairs",
        "variance",
        "parity",
        "momentum",
        "reversal",
        "garch",
        "regime",
        "blend",
        "backtest",
    ] = "backtest"
    first: str = ""
    second: str = ""
    level: float = Field(default=2, gt=0, le=100)
    symbol: str = ""
    strategy: Literal["rank", "long", "short"] = "long"
    borrow: float = Field(default=100, ge=0, le=5000)
    threshold: float = Field(default=0.4, ge=0, le=1)
    months: int = Field(default=0, ge=0, le=60)


@router.post("/report")
def report(data: Experiment, uid=Depends(owner), db=Depends(connection)):
    from src.api import backtest, strategies

    if data.kind == "backtest":
        settings = data.model_dump(exclude={"kind", "first", "second", "level"})
        run = backtest(**settings)
        title = (
            ("Basket" if data.strategy == "rank" else data.symbol)
            + " · "
            + data.strategy
            + " · "
            + data.model
        )
    else:
        settings = data.model_dump(
            include={"kind", "first", "second", "level", "cost", "model"}
        )
        run = strategies(**settings)
        title = (
            data.kind.title()
            + " · "
            + (
                " / ".join(run["symbols"])
                if len(run["symbols"]) <= 2
                else str(len(run["symbols"])) + " assets"
            )
        )
    return insert(
        db, uid, "report", title, dict(title=title, settings=settings, run=run)
    )


@router.get("/report/{item}")
def read(item: int, uid=Depends(owner), db=Depends(connection)):
    row = db.execute(
        "SELECT body FROM items WHERE id=? AND owner=? AND kind='report'", (item, uid)
    ).fetchone()
    if not row:
        raise HTTPException(404, "Report unavailable")
    return json.loads(row[0])


@router.post("/report/{item}/{action}")
def share(
    item: int,
    action: Literal["share", "revoke"],
    uid=Depends(owner),
    db=Depends(connection),
):
    link = secrets.token_urlsafe(32) if action == "share" else None
    if not db.execute(
        "UPDATE items SET link=? WHERE id=? AND owner=? AND kind='report'",
        (link, item, uid),
    ).rowcount:
        raise HTTPException(404, "Report unavailable")
    return {"link": link}


@router.get("/shared/{link}")
def public(link: str, db=Depends(connection)):
    row = db.execute(
        "SELECT body FROM items WHERE link=? AND kind='report'", (link,)
    ).fetchone()
    if not row:
        raise HTTPException(
            404, "This report is unavailable or its link has been revoked."
        )
    return json.loads(row[0])


@router.delete("/items/{item}")
def remove(item: int, uid=Depends(owner), db=Depends(connection)):
    if not db.execute("DELETE FROM items WHERE id=? AND owner=?", (item, uid)).rowcount:
        raise HTTPException(404, "Item unavailable")
    return {}
