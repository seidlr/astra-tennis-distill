"""Loopback only. No command strings, uploads or filesystem paths from clients."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import urlsplit

from .runner import ROOT, VARIANTS, run

FILES = {"/"+name: ROOT / "app" / name for name in
         ("index.html", "app.js", "runs.js", "court.js", "style.css", "clip.mp4")}
FILES["/"] = FILES["/index.html"]
for name in ("detections.json", "run-stats.json"):
    FILES["/"+name] = ROOT / "astra" / name
LOCK = Lock()


class Handler(BaseHTTPRequestHandler):
    def valid_host(self):
        return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}",
                                            f"localhost:{self.server.server_port}")

    def headers_for(self, mime, size=None):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; media-src blob: 'self'; img-src data:; frame-ancestors 'none'")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def do_GET(self):
        path = FILES.get(urlsplit(self.path).path)
        if not self.valid_host() or not path or not path.is_file():
            return self.send_error(404)
        content = path.read_bytes()
        self.headers_for(mimetypes.guess_type(path)[0] or "application/octet-stream", len(content))
        try:
            self.wfile.write(content)
        except ConnectionError:
            pass

    def emit(self, **message):
        try:
            self.wfile.write((json.dumps(message) + "\n").encode())
            self.wfile.flush()
        except ConnectionError:
            # Finish and reap the worker before letting another run acquire the lock.
            pass

    def do_POST(self):
        if (not self.valid_host() or self.headers.get("X-Rally") != "local"
                or self.headers.get("Origin") != "http://" + self.headers.get("Host", "")):
            return self.send_error(403)
        key = self.path.removeprefix("/run/")
        if not self.path.startswith("/run/") or key not in VARIANTS:
            return self.send_error(404)
        self.headers_for("application/x-ndjson")
        self.emit(stage="Waiting for detector")
        with LOCK, TemporaryDirectory(dir=ROOT / "out") as directory:
            try:
                result = run(key, lambda stage: self.emit(stage=stage), Path(directory))
                self.emit(result=result)
            except Exception as exc:
                print(exc, flush=True)
                self.emit(error=str(exc) if isinstance(exc, RuntimeError) else "Run failed. Check terminal.")


def create_server(port=8790):
    if not 8790 <= port <= 8799:
        raise ValueError("Choose a port between 8790 and 8799")
    (ROOT / "out").mkdir(exist_ok=True)
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    with create_server(int(os.environ.get("PORT", 8790))) as server:
        print(f"Rally analysis   http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
