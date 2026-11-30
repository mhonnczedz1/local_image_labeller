"""Serve the demo on this machine only (127.0.0.1) and open it in your browser.

  python scripts/serve.py [--port 8000] [--no-browser]

Run `python scripts/setup.py` once first. Nothing leaves your computer: the page loads the model from this
server and labels photos inside the browser tab.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
import webbrowser
from pathlib import Path

DEMO = Path(__file__).resolve().parent.parent / "demo"


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".wasm": "application/wasm"}

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not (DEMO / "assets" / "clip_vision_int8.onnx").exists() or not (DEMO / "vendor" / "ort.wasm.min.js").exists():
        raise SystemExit("The demo files are missing. Run: python scripts/setup.py")
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", a.port), functools.partial(Handler, directory=str(DEMO))) as srv:
        url = f"http://127.0.0.1:{a.port}/"
        print(f"Serving the demo at {url} (Ctrl+C to stop)")
        if not a.no_browser:
            webbrowser.open(url)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
