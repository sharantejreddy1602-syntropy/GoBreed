"""Exercise the web app on loopback with an isolated demo account."""

import os
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import requests
import uvicorn

import gobreed_auth

ROOT = Path(__file__).resolve().parents[1]


class WebAppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = ROOT / ".runtime"
        runtime.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=runtime)
        cls.addClassCleanup(temp.cleanup)
        folder = Path(temp.name)
        cls.enterClassContext(patch.object(gobreed_auth, "DATABASE", folder / "test.sqlite3"))
        cls.enterClassContext(patch.dict(os.environ, YOLO_CONFIG_DIR=temp.name,
                                         MPLCONFIGDIR=temp.name, YOLO_OFFLINE="true"))
        from Backend.app.app import app

        cls.password = gobreed_auth.create_demo()
        sock = socket.socket()
        cls.addClassCleanup(sock.close)
        sock.bind(("127.0.0.1", 0))
        cls.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join, 10)
        cls.addClassCleanup(setattr, server, "should_exit", True)
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("Local server failed to start")
            time.sleep(0.05)

    def test_session_and_prediction(self):
        with requests.Session() as client:
            client.trust_env = False
            def fetch(path, **kwargs):
                return client.request("POST" if kwargs else "GET", self.url + path,
                                      allow_redirects=False, timeout=90, **kwargs)

            for path in ("/", "/learn-more", "/login"):
                self.assertEqual(fetch(path).status_code, 200, path)
            self.assertEqual(fetch("/dashboard").headers["Location"], "/login")
            self.assertEqual(fetch("/predict", data={}).status_code, 401)
            form = {"username": "demo", "password": self.password}
            self.assertEqual(fetch("/login", data=form).headers["Location"], "/dashboard")
            for path in ("/dashboard", "/upload", "/know-about", "/index.html"):
                self.assertEqual(fetch(path).status_code, 200, path)
            pages = ROOT / "app/templates"
            for folder in ("css", "images"):
                for asset in (pages / folder).rglob("*"):
                    if asset.is_file():
                        path = "/" + asset.relative_to(pages).as_posix()
                        self.assertEqual(fetch(path).status_code, 200, path)

            bad = fetch("/predict", files={"file": ("bad.png", b"invalid")})
            self.assertEqual(bad.status_code, 400)
            with (pages / "images/gir.png").open("rb") as photo:
                response = fetch("/predict", files={"file": photo})
            self.assertEqual(response.status_code, 200)
            prediction = response.json()
            self.assertEqual(prediction["breed"], "Gir")
            self.assertTrue(0 <= prediction["confidence"] <= 100)
            self.assertEqual(fetch("/logout", data={}).status_code, 303)
            self.assertEqual(fetch("/dashboard").headers["Location"], "/login")
