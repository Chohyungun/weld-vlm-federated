"""Authenticated loopback relay for remote access to the inspection viewer."""

import argparse
import base64
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
from urllib.parse import urlsplit


def handler_for(credentials, endpoint_file, upstream_port=8871):
    expected_auth = (
        "Basic "
        + base64.b64encode(
            (credentials["username"] + ":" + credentials["password"]).encode()
        ).decode()
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reject(self, status, message):
            raw = message.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            if status == 401:
                self.send_header("WWW-Authenticate", 'Basic realm="Weld XAI", charset="UTF-8"')
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def relay(self):
            if not secrets.compare_digest(self.headers.get("Authorization", ""), expected_auth):
                return self.reject(401, "Login required")
            try:
                origin = json.loads(Path(endpoint_file).read_text(encoding="utf-8"))["public_url"]
                endpoint = urlsplit(origin)
                if (
                    endpoint.scheme != "https"
                    or not endpoint.netloc
                    or endpoint.username
                    or endpoint.path
                    or endpoint.query
                    or endpoint.fragment
                ):
                    raise ValueError("Invalid endpoint")
            except (OSError, ValueError, KeyError):
                return self.reject(503, "Tunnel is starting")
            if self.headers.get_all("Host") != [endpoint.netloc]:
                return self.reject(403, "Unexpected endpoint")
            path = urlsplit(self.path)
            if path.scheme or path.netloc or path.fragment:
                return self.reject(400, "Invalid request path")
            if self.command == "GET":
                if path.path not in ("/", "/api/items", "/api/result", "/api/image"):
                    return self.reject(404, "Not found")
            elif path.path != "/api/review" or path.query:
                return self.reject(404, "Not found")
            headers = {"Host": f"127.0.0.1:{upstream_port}"}
            payload = None
            if self.command == "POST":
                if self.headers.get_all("Origin") != [origin]:
                    return self.reject(403, "Same-origin request required")
                try:
                    lengths = self.headers.get_all("Content-Length", [])
                    if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
                        raise ValueError("Ambiguous body")
                    length = int(lengths[0])
                    if not 0 < length <= 16384:
                        raise ValueError("Invalid size")
                except ValueError:
                    return self.reject(400, "Invalid body size")
                self.connection.settimeout(20)
                payload = self.rfile.read(length)
                if len(payload) != length:
                    return self.reject(400, "Incomplete body")
                headers.update(
                    {
                        "Origin": f"http://127.0.0.1:{upstream_port}",
                        "Content-Type": "application/json",
                        "X-Review-Token": self.headers.get("X-Review-Token", ""),
                    }
                )
            connection = HTTPConnection("127.0.0.1", upstream_port, timeout=30)
            try:
                connection.request(self.command, self.path, body=payload, headers=headers)
                result = connection.getresponse()
                raw = result.read()
                self.send_response(result.status)
                for key in ("Content-Type", "Content-Security-Policy", "X-Content-Type-Options"):
                    value = result.getheader(key)
                    if value:
                        self.send_header(key, value)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (OSError, TimeoutError):
                self.reject(502, "Local viewer unavailable")
            finally:
                connection.close()

        do_GET = relay
        do_POST = relay

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--access-file", required=True, type=Path)
    parser.add_argument("--endpoint-file", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8872)
    args = parser.parse_args()
    access = json.loads(args.access_file.read_text(encoding="utf-8"))
    http = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(access, args.endpoint_file))
    print(f"Authenticated viewer relay listening on 127.0.0.1:{args.port}", flush=True)
    http.serve_forever()
