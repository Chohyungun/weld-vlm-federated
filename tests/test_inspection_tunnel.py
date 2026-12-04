"""Remote relay checks use a synthetic upstream; no research images or notes."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from inspection.tunnel_proxy import handler_for


def test_authenticated_relay_rewrites_only_trusted_origin(tmp_path):
    observed = []

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            observed.append(
                {
                    "method": self.command,
                    "host": self.headers.get("Host"),
                    "origin": self.headers.get("Origin"),
                    "auth": self.headers.get("Authorization"),
                    "token": self.headers.get("X-Review-Token"),
                    "body": body,
                }
            )
            raw = b'{"synthetic":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        do_GET = respond
        do_POST = respond

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    endpoint = tmp_path / "endpoint.json"
    endpoint.write_text(json.dumps({"public_url": "https://example.ngrok-free.dev"}))
    relay = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        handler_for(
            {"username": "test", "password": "synthetic-password"}, endpoint, upstream.server_port
        ),
    )
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in (upstream, relay)]
    for thread in threads:
        thread.start()
    base = f"http://127.0.0.1:{relay.server_port}"
    headers = {
        "Host": "example.ngrok-free.dev",
        "Authorization": "Basic " + base64.b64encode(b"test:synthetic-password").decode(),
    }

    def request(path="/api/items", extra=None, data=None):
        try:
            with urlopen(Request(base + path, headers=headers | (extra or {}), data=data)) as res:
                return res.status, res.read()
        except HTTPError as error:
            return error.code, error.read()

    try:
        assert request(extra={"Authorization": ""})[0] == 401
        assert request(extra={"Authorization": "Basic wrong"})[0] == 401
        assert request(extra={"Host": "attacker.example"})[0] == 403
        assert request("/protocol.json")[0] == 404
        assert request()[0] == 200
        assert observed[-1]["host"] == f"127.0.0.1:{upstream.server_port}"
        assert observed[-1]["auth"] is None
        for origin in ("https://attacker.example", "http://127.0.0.1:8871", "null", ""):
            assert request("/api/review", {"Origin": origin}, b"{}")[0] == 403
        valid = {"Origin": "https://example.ngrok-free.dev", "X-Review-Token": "synthetic-token"}
        assert request("/api/review", valid, b"{}")[0] == 200
        assert observed[-1]["origin"] == f"http://127.0.0.1:{upstream.server_port}"
        assert observed[-1]["token"] == "synthetic-token"
        assert observed[-1]["body"] == b"{}"
        assert request("/api/review", valid, b"x" * 16385)[0] == 400
        endpoint.write_text("{}")
        assert request()[0] == 503
    finally:
        for server in (relay, upstream):
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(timeout=5)
