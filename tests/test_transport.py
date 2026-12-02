"""Exercise endpoint policy, credential redirects, and TLS verification."""

from __future__ import annotations

import http.server
import os
import pathlib
import shutil
import ssl
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from unittest import mock

from wrencode import backends, transport


class TestEndpointPolicy(unittest.TestCase):
    def test_https_and_explicit_loopback_need_no_override(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            for url in (
                "https://api.example/v1",
                "http://localhost:8000/v1",
                "http://LOCALHOST.:8000/v1",
                "http://127.0.0.1:8000/v1",
                "http://127.0.0.2/v1",
                "http://[::1]:8000/v1",
            ):
                with self.subTest(url=url):
                    transport.validate_endpoint(url)

    def test_remote_plaintext_requires_exact_opt_in(self):
        for value in ("", "0", "false", "true", "yes"):
            with mock.patch.dict(os.environ, {"WRENCODE_ALLOW_INSECURE_HTTP": value}):
                for host in (
                    "api.example",
                    "ollama",
                    "10.0.0.1",
                    "192.168.1.1",
                    "localhost.example",
                    "2130706433",
                ):
                    with (
                        self.subTest(value=value, host=host),
                        self.assertRaisesRegex(ValueError, "requires HTTPS"),
                    ):
                        transport.validate_endpoint(f"http://{host}/v1")
        with mock.patch.dict(os.environ, {"WRENCODE_ALLOW_INSECURE_HTTP": "1"}):
            transport.validate_endpoint("http://ollama:11434/v1")

    def test_malformed_and_non_http_urls_never_open(self):
        with (
            mock.patch.dict(os.environ, {"WRENCODE_ALLOW_INSECURE_HTTP": "1"}),
            mock.patch("urllib.request.build_opener") as opener,
        ):
            for url in (
                "file:///etc/passwd",
                "ftp://localhost/file",
                "https:///v1",
                "https://user:pass@api.example/v1",
                "https://api.example/v1#part",
                "https://api.example:99999/v1",
                "https://api.example:0/v1",
                " https://api.example/v1",
                "https://api.example/\npath",
            ):
                with self.subTest(url=url), self.assertRaises(ValueError):
                    transport.open_url(url, timeout=1)
            opener.assert_not_called()

    def test_post_and_stream_refuse_remote_plaintext_before_network(self):
        with (
            mock.patch.dict(os.environ, {"WRENCODE_ALLOW_INSECURE_HTTP": "0"}),
            mock.patch("urllib.request.build_opener") as opener,
        ):
            with self.assertRaisesRegex(ValueError, "requires HTTPS"):
                backends._http_post(
                    "http://api.example/v1", {}, {"Authorization": "Bearer fixture"}
                )
            with self.assertRaisesRegex(ValueError, "requires HTTPS"):
                list(
                    backends._http_stream(
                        "http://api.example/v1", {}, {"x-api-key": "fixture"}
                    )
                )
            opener.assert_not_called()


class TestApiTransport(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(
            os.environ, {"WRENCODE_ALLOW_INSECURE_HTTP": "0", "NO_PROXY": "*"}
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.received = []
        self.location = ""
        self.status = 302
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                owner.received.append(
                    (self.server.server_port, self.path, dict(self.headers))
                )
                if self.path == "/redirect":
                    self.send_response(owner.status)
                    self.send_header("Location", owner.location)
                else:
                    self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

            do_POST = do_GET

            def log_message(self, *_):
                pass

        self.handler = Handler
        self.source = self.start_server()
        self.target = self.start_server()
        self.location = f"http://127.0.0.1:{self.target.server_port}/target"

    def start_server(self, context=None):
        server = http.server.HTTPServer(("127.0.0.1", 0), self.handler)
        if context:
            server.socket = context.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        return server

    def test_loopback_ignores_ambient_proxy(self):
        proxy = f"http://127.0.0.1:{self.target.server_port}"
        with (
            mock.patch.dict(
                os.environ,
                {
                    "HTTP_PROXY": proxy,
                    "http_proxy": proxy,
                    "NO_PROXY": "",
                    "no_proxy": "",
                },
            ),
            mock.patch("urllib.request.proxy_bypass", return_value=False),
            transport.open_url(
                f"http://127.0.0.1:{self.source.server_port}/", timeout=2
            ) as response,
        ):
            self.assertEqual(response.status, 200)
        self.assertEqual([r[0] for r in self.received], [self.source.server_port])

    def test_redirects_never_forward_credentials_or_bodies(self):
        for status in (301, 302, 303, 307, 308):
            self.status = status
            for data in (None, b'{"sensitive": "fixture"}'):
                self.received.clear()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{self.source.server_port}/redirect",
                    data=data,
                    headers={"Authorization": "Bearer fixture", "x-api-key": "fixture"},
                )
                with (
                    self.subTest(status=status, data=data),
                    self.assertRaises(urllib.error.HTTPError) as error,
                ):
                    transport.open_url(req, timeout=2)
                self.assertEqual(error.exception.code, status)
                error.exception.close()
                self.assertEqual(len(self.received), 1)
                self.assertEqual(self.received[0][0], self.source.server_port)

    @unittest.skipUnless(
        shutil.which("openssl"),
        "openssl is needed to generate a temporary TLS certificate",
    )
    def test_tls_verifies_certificates_and_rejects_downgrade(self):
        with tempfile.TemporaryDirectory() as directory:
            cert = pathlib.Path(directory) / "cert.pem"
            key = pathlib.Path(directory) / "key.pem"
            subprocess.run(
                [
                    "openssl",
                    "req",
                    "-x509",
                    "-newkey",
                    "rsa:2048",
                    "-nodes",
                    "-keyout",
                    str(key),
                    "-out",
                    str(cert),
                    "-days",
                    "1",
                    "-subj",
                    "/CN=127.0.0.1",
                    "-addext",
                    "subjectAltName=IP:127.0.0.1",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(cert, key)
            server = self.start_server(context)
            url = f"https://127.0.0.1:{server.server_port}"
            with self.assertRaises(urllib.error.URLError) as error:
                transport.open_url(url, timeout=2)
            self.assertIsInstance(error.exception.reason, ssl.SSLCertVerificationError)
            self.assertEqual(self.received, [])
            with mock.patch.dict(os.environ, {"SSL_CERT_FILE": str(cert)}):
                with transport.open_url(url, timeout=2) as response:
                    self.assertEqual(response.read(), b'{"ok": true}')
                self.received.clear()
                with self.assertRaises(urllib.error.HTTPError) as error:
                    transport.open_url(url + "/redirect", timeout=2)
                error.exception.close()
                self.assertEqual(
                    [entry[0] for entry in self.received], [server.server_port]
                )


if __name__ == "__main__":
    unittest.main()


class TestPostgresTransport(unittest.TestCase):
    def setUp(self):
        try:
            from psycopg.conninfo import conninfo_to_dict
        except ImportError:
            self.skipTest("history extra is not installed")
        self.parse = conninfo_to_dict
        self.env = mock.patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_remote_dsn_pins_verification(self):
        for dsn in (
            "postgresql://db.example/project",
            "host=db.example dbname=project",
            "service=production",
            "host=localhost,db.example",
            "host=localhost hostaddr=10.0.0.1",
            "dbname=postgresql://db.example/project",
        ):
            with self.subTest(dsn=dsn):
                safe = self.parse(transport.validate_postgres_dsn(dsn))
                self.assertEqual(safe["sslmode"], "verify-full")
                self.assertEqual(safe["gssencmode"], "disable")

    def test_remote_weaker_modes_require_separate_opt_in(self):
        for mode in ("disable", "allow", "prefer", "require", "verify-ca"):
            dsn = f"host=db.example sslmode={mode}"
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(ValueError, "verify-full"),
            ):
                transport.validate_postgres_dsn(dsn)
            with (
                mock.patch.dict(os.environ, {"WRENCODE_ALLOW_INSECURE_HTTP": "1"}),
                self.assertRaises(ValueError),
            ):
                transport.validate_postgres_dsn(dsn)
            with mock.patch.dict(os.environ, {"WRENCODE_ALLOW_INSECURE_POSTGRES": "1"}):
                self.assertEqual(transport.validate_postgres_dsn(dsn), dsn)

    def test_local_socket_and_explicit_loopbacks_keep_existing_options(self):
        for dsn in (
            "dbname=project",
            "host=/tmp sslmode=disable",
            "host=@socket",
            "host=localhost",
            "host=127.0.0.1",
            "host=::1",
            "host=127.0.0.1,::1 sslmode=disable",
        ):
            with self.subTest(dsn=dsn):
                self.assertEqual(transport.validate_postgres_dsn(dsn), dsn)

    def test_libpq_environment_cannot_bypass_verification(self):
        for variable in ("PGHOST", "PGHOSTADDR", "PGSERVICE", "PGDATABASE"):
            value = (
                "postgresql://db.example/db" if variable == "PGDATABASE" else "10.0.0.1"
            )
            with mock.patch.dict(os.environ, {variable: value}):
                self.assertEqual(
                    self.parse(transport.validate_postgres_dsn(""))["sslmode"],
                    "verify-full",
                )
        with (
            mock.patch.dict(
                os.environ, {"PGHOST": "db.example", "PGSSLMODE": "disable"}
            ),
            self.assertRaises(ValueError),
        ):
            transport.validate_postgres_dsn("dbname=project")
