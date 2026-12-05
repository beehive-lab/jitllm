"""jitllm pull and --model owner/repo[:QUANT]: references, file choice, the cache, verification."""
import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from test_launcher_flags import launcher

COMMIT = "c0ffee" * 6 + "abcd"
PAYLOAD = bytes(range(256)) * 4096  # 1 MiB
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


class FakeHub(BaseHTTPRequestHandler):
    files = {"model-Q8_0.gguf": PAYLOAD, "model-Q4_K_M.gguf": b"q4" * 100, "README.md": b"hi"}
    published_sha = {}
    downloads = []
    ranges = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/api/models/acme/tiny/revision/"):
            siblings = []
            for name, data in self.files.items():
                entry = {"rfilename": name}
                if name.endswith(".gguf"):
                    sha = self.published_sha.get(name, hashlib.sha256(data).hexdigest())
                    entry["lfs"] = {"sha256": sha, "size": len(data)}
                siblings.append(entry)
            body = json.dumps({"sha": COMMIT, "siblings": siblings}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        prefix = f"/acme/tiny/resolve/{COMMIT}/"
        if self.path.startswith(prefix):
            name = self.path[len(prefix):]
            data = self.files[name]
            FakeHub.downloads.append(name)
            start = 0
            if self.headers.get("Range"):
                FakeHub.ranges.append(self.headers["Range"])
                start = int(self.headers["Range"].split("=")[1].split("-")[0])
                self.send_response(206)
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            self.wfile.write(data[start:])
            return
        self.send_response(404)
        self.end_headers()


class Pull(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.endpoint = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = {k: os.environ.get(k) for k in ("HF_HUB_CACHE", "HF_HUB_OFFLINE", "HF_TOKEN", "HF_HOME")}
        os.environ["HF_HUB_CACHE"] = self.tmp.name
        os.environ["HF_HOME"] = self.tmp.name  # no token file there
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("HF_TOKEN", None)
        launcher.HUB_ENDPOINT = self.endpoint
        FakeHub.downloads.clear()
        FakeHub.ranges.clear()
        FakeHub.published_sha.clear()

    def tearDown(self):
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def resolve(self, ref, **kw):
        return launcher.resolve_model_ref(ref, progress=io.StringIO(), **kw)

    def test_references_and_local_paths(self):
        self.assertEqual(("acme", "tiny", "main", None, "Q8_0"), launcher.parse_model_ref("acme/tiny:Q8_0"))
        self.assertEqual(("acme", "tiny", "v2", "sub/m.gguf", None),
                         launcher.parse_model_ref("acme/tiny@v2/sub/m.gguf"))
        self.assertIsNone(launcher.parse_model_ref("model.gguf"))
        self.assertIsNone(launcher.parse_model_ref("models/missing.gguf"))
        self.assertIsNone(launcher.parse_model_ref("./acme/tiny"))
        with tempfile.NamedTemporaryFile(suffix=".gguf") as local:
            self.assertIsNone(launcher.parse_model_ref(local.name))

    def test_the_file_choice_refuses_to_guess(self):
        files = ["a-Q8_0.gguf", "a-Q4_K_M.gguf", "mmproj-a-f16.gguf", "b-Q4_K_M-00001-of-00002.gguf"]
        self.assertEqual("a-Q8_0.gguf", launcher.choose_gguf(files, None, "q8_0", "x"))
        with self.assertRaisesRegex(launcher.HubError, "several"):
            launcher.choose_gguf(files, None, "Q4_K_M", "x")
        with self.assertRaisesRegex(launcher.HubError, "several"):
            launcher.choose_gguf(["a-Q8_0.gguf", "a-Q4_0.gguf"], None, None, "x")
        self.assertEqual("a-Q8_0.gguf", launcher.choose_gguf(["a-Q8_0.gguf", "mmproj-f16.gguf"], None, None, "x"))
        with self.assertRaisesRegex(launcher.HubError, "split"):
            launcher.choose_gguf(files, "b-Q4_K_M-00001-of-00002.gguf", None, "x")
        with self.assertRaisesRegex(launcher.HubError, "no .gguf matching"):
            launcher.choose_gguf(files, None, "Q2_K", "x")

    def test_download_lands_in_the_hugging_face_cache_layout(self):
        path = self.resolve("acme/tiny:Q8_0")
        root = Path(self.tmp.name) / "models--acme--tiny"
        self.assertEqual(root / "snapshots" / COMMIT / "model-Q8_0.gguf", path)
        self.assertEqual(PAYLOAD, path.read_bytes())
        self.assertTrue((root / "blobs" / PAYLOAD_SHA).is_file())
        self.assertEqual(COMMIT, (root / "refs" / "main").read_text())
        self.assertEqual(["model-Q8_0.gguf"], FakeHub.downloads)

    def test_a_cached_file_is_not_downloaded_again_and_resolves_offline(self):
        first = self.resolve("acme/tiny:Q8_0")
        second = self.resolve("acme/tiny:Q8_0")
        self.assertEqual(first, second)
        self.assertEqual(1, len(FakeHub.downloads))
        launcher.HUB_ENDPOINT = "http://127.0.0.1:9"  # nothing listens: offline must not touch it
        self.assertEqual(first, self.resolve("acme/tiny:Q8_0", offline=True))
        os.environ["HF_HUB_OFFLINE"] = "1"
        self.assertEqual(first, self.resolve("acme/tiny:Q8_0"))
        with self.assertRaisesRegex(launcher.HubError, "not in the cache"):
            self.resolve("acme/tiny:Q4_K_M")

    def test_a_wrong_checksum_is_refused_and_leaves_nothing(self):
        FakeHub.published_sha["model-Q8_0.gguf"] = "0" * 64
        with self.assertRaisesRegex(launcher.HubError, "SHA-256 mismatch"):
            self.resolve("acme/tiny:Q8_0")
        blobs = Path(self.tmp.name) / "models--acme--tiny" / "blobs"
        self.assertEqual([], list(blobs.iterdir()))

    def test_a_partial_download_resumes(self):
        blobs = Path(self.tmp.name) / "models--acme--tiny" / "blobs"
        blobs.mkdir(parents=True)
        (blobs / (PAYLOAD_SHA + ".incomplete")).write_bytes(PAYLOAD[:300000])
        path = self.resolve("acme/tiny:Q8_0")
        self.assertEqual(["bytes=300000-"], FakeHub.ranges)
        self.assertEqual(PAYLOAD, path.read_bytes())

    def test_pull_prints_the_path_and_fails_cleanly(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(0, launcher.pull_main(["acme/tiny:Q8_0"]))
        self.assertTrue(out.getvalue().strip().endswith("snapshots/" + COMMIT + "/model-Q8_0.gguf"))
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(1, launcher.pull_main(["acme/missing:Q8_0", "--offline"]))
            self.assertEqual(1, launcher.pull_main(["acme/nothere"]))
        self.assertIn("not found", err.getvalue())


if __name__ == "__main__":
    unittest.main()
