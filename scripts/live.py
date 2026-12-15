"""Serve the local Inkling Atlas page and session-protected surgery API."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
from threading import Lock

if __package__:
    from . import inkling_engine as atlas
else:
    import inkling_engine as atlas


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _headers(self, status, mime, length=None):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Access-Control-Allow-Origin", self.server.origin)
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "font-src data:; img-src data: blob:; connect-src 'self' blob:; "
            "worker-src blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()

    def _respond(self, obj, status=200):
        data = _json(obj)
        self._headers(status, "application/json", len(data))
        self.wfile.write(data)

    def _authorized(self, page=False):
        origin = self.headers.get("Origin")
        session = self.headers.get("X-Atlas-Session", "")
        if (
            self.headers.get_all("Host") != [self.server.host]
            or (origin is not None and origin != self.server.origin)
            or (self.command == "POST" and origin != self.server.origin)
            or (not page and (not session.isascii() or not secrets.compare_digest(session, self.server.key)))
        ):
            self._respond({"error": "Invalid local origin or Atlas session"}, 403)
            return False
        return True

    def do_GET(self):
        page = self.path in ("/", "/index.html")
        if not self._authorized(page):
            return
        if page:
            path = atlas.ROOT / "index.html"
            if not path.is_file():
                return self._respond({"error": "Build index.html first"}, 404)
            meta = f'<meta name="local-recorder" content="{self.server.key}">'
            html = path.read_bytes().replace(b"<head>", b"<head>" + meta.encode(), 1)
            self._headers(200, "text/html", len(html))
            self.wfile.write(html)
            return
        engine = self.server.engine
        with self.server.busy:
            if self.path == "/api/status":
                data = dict(
                    model_id=engine.model_id,
                    mock=isinstance(engine, atlas.MockInklingEngine),
                    format=atlas.FORMAT,
                    config=engine.config,
                    peak_metal_gb=engine.peak_metal_gb(),
                    active_weight_edits=engine._weight_edits.copy(),
                    cached_models=[name for _, name in atlas.cached_models()],
                    presets=json.loads((atlas.ROOT / "scripts/examples.json").read_text()),
                    editable_tensors=engine.list_editable_tensors(),
                    loop_passes=engine.loop_passes,
                    chat_mode=engine.chat_mode,
                    hooks=engine.hooks,
                )
            elif self.path == "/api/recipe":
                data = engine.recipe()
            else:
                return self._respond({"error": "Unknown route"}, 404)
        self._respond(data)

    def _emit(self, **obj):
        self.wfile.write(_json(obj) + b"\n")
        self.wfile.flush()

    def _dispatch(self, body):
        engine = self.server.engine
        if self.path == "/api/run":
            return engine.run_trace(**body)
        if self.path == "/api/patch/sweep":
            return engine.patch_sweep(**body)
        if self.path == "/api/neurons/inspect":
            return engine.inspect_neurons(**body)
        if self.path == "/api/tensor/inspect":
            return engine.inspect_tensor(**body)
        if self.path == "/api/weight/edit":
            edit = engine.edit_weight(body)
            return dict(edit=edit, active_weight_edits=engine._weight_edits.copy())
        if self.path == "/api/weight/revert":
            return engine.revert_weight(**body)
        if self.path == "/api/recipe":
            recipe = engine.import_recipe(body.get("recipe", body))
            return dict(recipe=recipe, active_weight_edits=engine._weight_edits.copy())
        return None

    def do_POST(self):
        if not self._authorized():
            return
        if self.headers.get_content_type() != "application/json":
            return self._respond({"error": "Expected application/json"}, 415)
        streaming = False
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("Invalid body size")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict) or "progress" in body:
                raise ValueError("Expected a JSON request object")
            with self.server.busy:
                sweep = (
                    self.path == "/api/patch/sweep" and self.headers.get("Accept") == "application/x-ndjson"
                )
                if self.path == "/record" or sweep:
                    self._headers(200, "application/x-ndjson")
                    streaming = True
                    run = self.server.engine.patch_sweep if sweep else self.server.engine.run_trace
                    result = run(**body, progress=lambda done, total: self._emit(done=done, total=total))
                else:
                    result = self._dispatch(body)
            if streaming:
                if sweep:
                    self._emit(sweep=result)
                else:
                    self._emit(recording=result["recording"])
            elif result is None:
                self._respond({"error": "Unknown route"}, 404)
            else:
                self._respond(result)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            bad_input = isinstance(exc, (ValueError, KeyError, TypeError, IndexError, ArithmeticError))
            message = str(exc) if bad_input else f"Engine error ({type(exc).__name__}): {exc}"
            if streaming:
                self._emit(error=message)
            else:
                self._respond({"error": message}, 400 if bad_input else 500)


def make_server(engine, port=4174):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.host = f"127.0.0.1:{server.server_port}"
    server.origin = f"http://{server.host}"
    server.key = secrets.token_hex(24)
    server.engine = engine
    server.busy = Lock()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--port", type=int, default=4174)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    if args.mock:
        engine = atlas.MockInklingEngine()
    else:
        atlas.auto_reexec_into_inkling_venv()
        engine = atlas.InklingSurgeryEngine(args.model)
    with make_server(engine, args.port) as server:
        print(f"Inkling Atlas ({engine.model_id}) on {server.origin}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
