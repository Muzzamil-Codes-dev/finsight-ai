#!/bin/bash
# Double-click in Finder or run "./Start FinSight.command" --refresh in Terminal.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

if [[ "${1:-}" == --container ]]; then
    # The production image already has a compiled UI and installed packages.
    python=python
else
    python=.venv/bin/python
    if ! command -v npm >/dev/null; then
        echo "Install Node.js 22.12+ (including npm) before starting FinSight." >&2
        exit 1
    fi
    if [[ ! -x "$python" ]]; then
        if command -v uv >/dev/null; then
            uv venv --python 3.12 .venv
        elif command -v python3.12 >/dev/null; then
            python3.12 -m venv .venv
        else
            echo "Install uv or Python 3.12 before starting FinSight." >&2
            exit 1
        fi
    fi
    if [[ requirements-web.txt -nt .venv/.finsight-installed ]]; then
        if command -v uv >/dev/null; then
            uv pip install --python "$python" -r requirements-web.txt
        else
            "$python" -m pip install -r requirements-web.txt
        fi
        touch .venv/.finsight-installed
    fi
    (
        cd web
        if [[ ! -x node_modules/.bin/vite || package-lock.json -nt node_modules/.package-lock.json ]]; then
            npm ci --include=dev --no-audit --no-fund
        fi
        npm run build
    )
fi

exec "$python" -u - "$@" <<'PY'
import argparse
import socket
import subprocess
import sys
from pathlib import Path

import uvicorn

parser = argparse.ArgumentParser(prog="Start FinSight.command")
parser.add_argument("--container", action="store_true", help=argparse.SUPPRESS)
parser.add_argument("--refresh", action="store_true", help="Download prices and refit every model")
parser.add_argument("--prepare-only", action="store_true", help="Build the workspace and exit")
parser.add_argument("--no-browser", action="store_true", help="Leave the browser closed")
args = parser.parse_args()

import json
from src.config import load_config
snapshot=Path("results/workspace.json")
if args.refresh or not snapshot.is_file() or list(json.loads(snapshot.read_text())) != load_config().data.tickers:
    from src.config import absolute_path, load_config
    from src.data.collect import collect_all
    from src.research import build

    cfg = load_config().data
    raw = absolute_path(cfg.raw_dir)
    absolute_path("results")
    missing = [
        symbol for symbol in cfg.tickers
        if args.refresh or snapshot.is_file() or not (raw / f"{symbol}.csv").is_file()
    ]
    if missing:
        print("Downloading adjusted prices for", ", ".join(missing))
        collect_all(missing)
    print("Training models on historical data. This can take several minutes.")
    build()

if args.prepare_only:
    print("FinSight is ready.")
    sys.exit(0)

if args.container:
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000)
    sys.exit(0)

# Reserve our own socket before opening a URL. Never open another local service.
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", 8000))
    except OSError:
        sock.bind(("127.0.0.1", 0))
    sock.listen()
    url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
    from src.api import app

    print(f"FinSight is available at {url}  Press Control-C to stop.")
    if sys.platform == "darwin" and not args.no_browser:
        subprocess.Popen(["/usr/bin/open", url])
    uvicorn.Server(uvicorn.Config(app)).run(sockets=[sock])
PY
