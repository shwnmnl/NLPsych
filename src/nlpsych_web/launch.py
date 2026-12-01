"""The `nlpsych-web` command: start the local workspace server and open it in the browser."""

from __future__ import annotations

import argparse
import os
import tempfile
import webbrowser
from threading import Timer


def main() -> None:
    # Numba and Matplotlib need writable caches in packaged/managed runtimes.
    # This changes only local compilation caches, never model inputs or methods.
    # Permutation tests start worker processes; Hugging Face tokenizers must not be
    # multithreaded when that happens (avoids deadlock warnings and stalls).
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault(
        "NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "nlpsych-numba-cache")
    )
    os.environ.setdefault(
        "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "nlpsych-matplotlib-cache")
    )
    parser = argparse.ArgumentParser(
        description="Start the local NLPsych workspace (only reachable from this computer)."
    )
    parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the local interface in the default browser.",
    )
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be between 1024 and 65535")
    import uvicorn

    if not args.no_browser:
        Timer(1.0, webbrowser.open, args=(f"http://{args.host}:{args.port}",)).start()
    uvicorn.run("nlpsych_web.api:create_app", factory=True, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
