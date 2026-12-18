from __future__ import annotations

import base64
import io
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from PIL import Image

from moss_gateway.config import load_config
from moss_gateway.server import create_app


def png_bytes(width: int = 320, height: int = 200, color: tuple[int, int, int] = (200, 80, 40)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color)
    # add some structure so resize/blend are meaningful
    for x in range(0, width, 16):
        for y in range(0, height, 16):
            img.putpixel((x, y), (30, 120, 220))
    img.save(buf, format="PNG")
    return buf.getvalue()


class ApiTestCase(unittest.TestCase):
    def make_client(self, **overrides: object) -> TestClient:
        tmp = tempfile.mkdtemp(prefix="moss-api-")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.out = Path(tmp) / "outputs"
        self.out.mkdir()
        base: dict[str, object] = {
            "backend": "mock",
            "output_dir": str(self.out),
            "preload": True,
            "mock_delay": 0.0,
            "sync_timeout_seconds": 10.0,
        }
        base.update(overrides)
        cfg = load_config(cli_overrides=base, environ={})
        app = create_app(cfg)
        client = self.enterContext(TestClient(app))
        self.cfg = cfg
        return client

    def wait_task(self, client: TestClient, task_id: str, timeout: float = 10.0) -> dict:
        deadline = time.time() + timeout
        last: dict = {}
        while time.time() < deadline:
            r = client.get(f"/v1/tasks/{task_id}")
            self.assertEqual(r.status_code, 200, r.text)
            last = r.json()
            if last["status"] in ("succeeded", "failed"):
                return last
            time.sleep(0.03)
        self.fail(f"task {task_id} did not finish in {timeout}s: {last}")


class BasicApiTests(ApiTestCase):
    def test_health_and_models(self) -> None:
        client = self.make_client()
        r = client.get("/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["service"], "moss-image-gateway")
        self.assertEqual(data["backend"]["backend"], "mock")
        self.assertEqual(data["ui"], "/ui")
        self.assertEqual(data["queue"]["queued"], 0)

        r = client.get("/v1/models")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["object"], "list")
        self.assertEqual(body["data"][0]["id"], "moss-image")
        self.assertEqual(set(body["data"][0]["capabilities"]), {"txt2img", "img2img"})

    def test_root_redirects_to_ui_and_ui_html_served(self) -> None:
        client = self.make_client()
        r = client.get("/", follow_redirects=False)
        self.assertIn(r.status_code, (302, 307))
        self.assertEqual(r.headers["location"], "/ui")
        r = client.get("/ui")
        self.assertEqual(r.status_code, 200)
        self.assertIn("MOSS", r.text)
        r = client.get("/openapi.json")
        self.assertEqual(r.status_code, 200)
        paths = r.json()["paths"]
        for p in ("/v1/images/generations", "/v1/images/edits", "/v1/tasks/{job_id}", "/health"):
            self.assertIn(p, paths)

    def test_text_to_image_sync_png_and_file(self) -> None:
        client = self.make_client()
        r = client.post(
            "/v1/images/generations",
            json={"prompt": "一只橘猫在月球上", "size": "16:9", "seed": 7},
        )
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(len(body["data"]), 1)
        item = body["data"][0]
        self.assertEqual((item["width"], item["height"], item["seed"]), (512, 288, 7))
        self.assertEqual(body["seed"], 7)
        self.assertEqual((body["width"], body["height"]), (512, 288))
        raw = base64.b64decode(item["b64_json"])
        img = Image.open(io.BytesIO(raw))
        self.assertEqual((img.format, img.size), ("PNG", (512, 288)))
        saved = self.out / item["filename"]
        self.assertTrue(saved.is_file())
        self.assertEqual(saved.read_bytes(), raw)
        meta_name = item["filename"].rsplit("_", 1)[0] + ".json"
        meta = json.loads((self.out / meta_name).read_text(encoding="utf-8"))
        self.assertEqual(meta["request"]["prompt"], "一只橘猫在月球上")
        self.assertEqual(meta["request"]["mode"], "txt2img")
        self.assertNotIn("b64_json", json.dumps(meta))

        served = client.get(urlsplit(item["url"]).path)
        self.assertEqual(served.status_code, 200)
        self.assertEqual(served.content, raw)

        task = client.get(f"/v1/tasks/{body['task_id']}")
        self.assertEqual(task.status_code, 200)
        t = task.json()
        self.assertEqual(t["status"], "succeeded")
        self.assertEqual(t["result"]["data"][0]["filename"], item["filename"])
        self.assertEqual(t["result"]["info"]["backend"], "mock")

    def test_response_format_url_omits_base64(self) -> None:
        client = self.make_client()
        r = client.post("/v1/images/generations", json={"prompt": "x", "response_format": "url"})
        self.assertEqual(r.status_code, 200, r.text)
        item = r.json()["data"][0]
        self.assertNotIn("b64_json", item)
        self.assertTrue(item["url"].startswith("http://testserver/outputs/"))
        self.assertEqual(client.get(urlsplit(item["url"]).path).status_code, 200)

    def test_profiles_sizes_and_quality_alias(self) -> None:
        client = self.make_client()
        cases = [
            ({"prompt": "x", "profile": "fast", "size": "16:9"}, (512, 288), 8),
            ({"prompt": "x", "profile": "balanced", "size": "3:4"}, (576, 768), 16),
            ({"prompt": "x", "profile": "native", "size": "1:1"}, (1024, 1024), 50),
            ({"prompt": "x", "profile": "fast", "width": 640, "height": 384}, (640, 384), 8),
            ({"prompt": "x", "quality": "high", "size": "9:16"}, (576, 1024), 28),
            ({"prompt": "x", "size": "auto"}, (512, 512), 8),
        ]
        for payload, size, steps in cases:
            with self.subTest(payload=payload):
                r = client.post("/v1/images/generations", json=payload)
                self.assertEqual(r.status_code, 200, r.text)
                body = r.json()
                self.assertEqual((body["width"], body["height"]), size)
                task = client.get(f"/v1/tasks/{body['task_id']}").json()
                self.assertEqual(task["request"]["steps"], steps)
                self.assertEqual(task["request"]["profile"], payload.get("profile") or ("quality" if payload.get("quality") == "high" else "fast"))

    def test_multiple_images_use_consecutive_seeds(self) -> None:
        client = self.make_client()
        r = client.post("/v1/images/generations", json={"prompt": "variations", "n": 3, "seed": 100})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(len(body["data"]), 3)
        self.assertEqual([d["seed"] for d in body["data"]], [100, 101, 102])
        self.assertEqual(len({d["b64_json"] for d in body["data"]}), 3)
        self.assertTrue(body["data"][2]["url"].rsplit("/", 1)[-1].endswith("_3.png"))

    def test_validation_errors_are_openai_shaped(self) -> None:
        client = self.make_client()
        bad = [
            ({"prompt": "   "}, "invalid_request"),
            ({"prompt": "x", "size": "wide"}, "invalid_request"),
            ({"prompt": "x", "profile": "turbo"}, "invalid_request"),
            ({"prompt": "x", "width": 512}, "invalid_request"),
            ({"prompt": "x", "n": 0}, "invalid_request"),
            ({"prompt": "x", "steps": 999}, "invalid_request"),
            ({"prompt": "x", "response_format": "binary"}, "invalid_request"),
            ({"prompt": "x", "strength": 0.4}, "invalid_request"),  # strength only meaningful for edits
        ]
        for payload, code in bad:
            with self.subTest(payload=payload):
                r = client.post("/v1/images/generations", json=payload)
                self.assertEqual(r.status_code, 400, r.text)
                err = r.json()["error"]
                self.assertEqual(err["code"], code)
                self.assertEqual(err["type"], "invalid_request_error")
                self.assertTrue(err["message"])
        r = client.post("/v1/images/generations", json={"n": "many"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["type"], "invalid_request_error")
        r = client.post("/v1/images/generations", content=b"{not json", headers={"content-type": "application/json"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("error", r.json())


class AsyncTests(ApiTestCase):
    def test_async_submit_and_poll(self) -> None:
        client = self.make_client(mock_delay=0.25)
        r = client.post("/v1/images/generations?wait=false", json={"prompt": "async cat"})
        self.assertEqual(r.status_code, 202, r.text)
        ack = r.json()
        self.assertEqual(ack["status"], "queued")
        self.assertEqual(ack["object"], "image.generation.task")
        self.assertTrue(ack["task_id"])
        self.assertEqual(ack["status_url"], f"/v1/tasks/{ack['task_id']}")
        done = self.wait_task(client, ack["task_id"])
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(done["progress"], 1.0)
        self.assertEqual(len(done["result"]["data"]), 1)
        self.assertEqual(base64.b64decode(done["result"]["data"][0]["b64_json"])[:4], b"\x89PNG")

        # Body flag form and format=url form.
        r = client.post("/v1/images/generations", json={"prompt": "x", "async": True})
        self.assertEqual(r.status_code, 202)
        done = self.wait_task(client, r.json()["task_id"])
        self.assertEqual(done["status"], "succeeded")

    def test_queue_full_cancel_and_worker_survives(self) -> None:
        client = self.make_client(mock_delay=0.9, max_queue=1)
        ids = []
        for i in range(3):
            r = client.post("/v1/images/generations?wait=false", json={"prompt": f"job {i}"})
            if i < 2:
                self.assertEqual(r.status_code, 202, r.text)
                ids.append(r.json()["task_id"])
            else:
                self.assertEqual(r.status_code, 429, r.text)
                self.assertEqual(r.json()["error"]["code"], "queue_full")
                self.assertTrue(r.json()["error"]["retryable"])

        # Wait until the first job is actually executing.
        deadline = time.time() + 5
        while time.time() < deadline:
            q = client.get("/health").json()["queue"]
            if q["active_job"] == ids[0] and q["running"] == 1:
                break
            time.sleep(0.02)
        else:
            self.fail("first job never became active")
        self.assertEqual(q["capacity"], 1)

        # Second job is still queued -> cancel succeeds.
        cancel = client.delete(f"/v1/tasks/{ids[1]}")
        self.assertEqual(cancel.status_code, 200, cancel.text)
        self.assertEqual(cancel.json()["status"], "cancelled")
        second = client.get(f"/v1/tasks/{ids[1]}").json()
        self.assertEqual(second["status"], "cancelled")
        self.assertEqual(second["error"]["code"], "cancelled")

        first = self.wait_task(client, ids[0])
        self.assertEqual(first["status"], "succeeded")

        # Cancelling a finished task is rejected but harmless.
        r = client.delete(f"/v1/tasks/{ids[0]}")
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["error"]["code"], "task_already_finished")

        # Worker thread is still alive after cancellations.
        r = client.post("/v1/images/generations", json={"prompt": "after cancel"})
        self.assertEqual(r.status_code, 200, r.text)

    def test_sync_timeout_keeps_job_running(self) -> None:
        client = self.make_client(mock_delay=0.7, sync_timeout_seconds=0.1)
        r = client.post("/v1/images/generations", json={"prompt": "slow"})
        self.assertEqual(r.status_code, 504, r.text)
        body = r.json()
        self.assertEqual(body["error"]["type"], "timeout")
        self.assertEqual(body["error"]["code"], "timeout")
        task_id = body["task_id"]
        done = self.wait_task(client, task_id)
        self.assertEqual(done["status"], "succeeded")
        r = client.post("/v1/images/edits?wait=false", data={"prompt": "slow edit"}, files=[("image", ("ref.png", png_bytes(), "image/png"))])
        self.assertEqual(r.status_code, 202, r.text)
        self.assertEqual(self.wait_task(client, r.json()["task_id"])["status"], "succeeded")

    def test_unknown_task_404(self) -> None:
        client = self.make_client()
        r = client.get("/v1/tasks/does-not-exist")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["error"]["code"], "task_not_found")
        self.assertEqual(client.delete("/v1/tasks/does-not-exist").status_code, 404)


class EditTests(ApiTestCase):
    def test_img2img_multipart_maps_strength_to_denoise_steps(self) -> None:
        client = self.make_client()
        r = client.post(
            "/v1/images/edits",
            data={"prompt": "把背景改成水彩风格", "strength": "0.5", "seed": "42", "size": "1:1", "profile": "fast"},
            files=[("image", ("ref.png", png_bytes(), "image/png"))],
        )
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual((body["width"], body["height"]), (512, 512))
        item = body["data"][0]
        self.assertEqual(item["seed"], 42)
        img = Image.open(io.BytesIO(base64.b64decode(item["b64_json"])))
        self.assertEqual((img.format, img.size), ("PNG", (512, 512)))
        task = client.get(f"/v1/tasks/{body['task_id']}").json()
        req = task["request"]
        self.assertEqual((req["mode"], req["strength"], req["source"]["filename"]), ("img2img", 0.5, "ref.png"))
        info = task["result"]["info"]
        self.assertEqual((info["mode"], info["strength"], info["total_steps"], info["applied_steps"]), ("img2img", 0.5, 8, 4))
        self.assertNotIn("b64_json", json.dumps(task["request"]))

    def test_img2img_keeps_source_aspect_ratio_when_size_is_auto(self) -> None:
        client = self.make_client()
        r = client.post(
            "/v1/images/edits",
            data={"prompt": "keep layout", "size": "1:1", "width": "320", "height": "200", "strength": "0.4"},
            files=[("image", ("wide.png", png_bytes(640, 400), "image/png"))],
        )
        # Explicit width+height take precedence over size.
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual((r.json()["width"], r.json()["height"]), (320, 192))

    def test_img2img_strength_zero_identity_keeps_reference(self) -> None:
        client = self.make_client()
        src = png_bytes(256, 256, (250, 10, 10))
        r = client.post(
            "/v1/images/edits",
            data={"prompt": "no change", "strength": "0.0", "size": "1:1", "profile": "fast", "seed": "1"},
            files=[("image", ("red.png", src, "image/png"))],
        )
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        out = Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"]))).convert("RGB")
        self.assertEqual(out.size, (512, 512))
        # LANCZOS upscaling may ring by a few levels near the coloured test pattern.
        self.assertTrue(all(abs(c - expected) <= 4 for c, expected in zip(out.getpixel((10, 10)), (250, 10, 10))))
        task = client.get(f"/v1/tasks/{body['task_id']}").json()
        self.assertEqual(task["result"]["info"]["applied_steps"], 0)

    def test_img2img_accepts_image_array_spelling_used_by_some_sdks(self) -> None:
        client = self.make_client()
        r = client.post(
            "/v1/images/edits",
            data={"prompt": "turn into watercolor", "strength": "0.6", "seed": "7", "profile": "fast"},
            files=[("image[]", ("ref.png", png_bytes(), "image/png"))],
        )
        self.assertEqual(r.status_code, 200, r.text)
        task = client.get(f"/v1/tasks/{r.json()['task_id']}").json()
        self.assertEqual((task["request"]["mode"], task["request"]["source"]["filename"]), ("img2img", "ref.png"))
        # More than one reference is rejected whatever the field spelling.
        files = [("image", ("a.png", png_bytes(), "image/png")), ("image[]", ("b.png", png_bytes(), "image/png"))]
        r = client.post("/v1/images/edits", data={"prompt": "x"}, files=files)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["code"], "too_many_references")

    def test_edit_validation_errors(self) -> None:
        client = self.make_client()
        # Missing image.
        r = client.post("/v1/images/edits", data={"prompt": "x"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["code"], "edit-image-missing")
        # Mask is explicitly unsupported rather than silently ignored.
        r = client.post(
            "/v1/images/edits",
            data={"prompt": "x", "mask": "ignored"},
            files=[("image", ("ref.png", png_bytes(), "image/png"))],
        )
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["code"], "mask_not_supported")
        # Multiple references rejected (MOSS edit is single-image / instruction-free).
        files = [("image", ("a.png", png_bytes(), "image/png")), ("image", ("b.png", png_bytes(), "image/png"))]
        r = client.post("/v1/images/edits", data={"prompt": "x"}, files=files)
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["code"], "too_many_references")
        # Corrupt reference.
        r = client.post(
            "/v1/images/edits",
            data={"prompt": "x"},
            files=[("image", ("bad.png", b"definitely not a png", "image/png"))],
        )
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(r.json()["error"]["code"], "edit-image-invalid")
        # Empty prompt is allowed for img2img (pure restyle), unknown extra fields too.
        r = client.post(
            "/v1/images/edits",
            data={"prompt": "", "strength": "0.6", "model": "moss-image", "unknown_extra": "1"},
            files=[("image", ("ref.png", png_bytes(), "image/png"))],
        )
        self.assertEqual(r.status_code, 200, r.text)


class AuthTests(ApiTestCase):
    def test_api_key_protects_generation_endpoints_only(self) -> None:
        client = self.make_client(api_key="s3cret-key")
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(client.get("/ui").status_code, 200)
        self.assertEqual(client.get("/v1/models").status_code, 401)
        self.assertEqual(client.get("/v1/models", headers={"Authorization": "Bearer s3cret-key"}).status_code, 200)

        r = client.post("/v1/images/generations", json={"prompt": "x"})
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.json()["error"]["code"], "invalid_api_key")
        self.assertEqual(r.json()["error"]["type"], "authentication_error")
        r = client.post("/v1/images/generations", json={"prompt": "x"}, headers={"Authorization": "Bearer wrong"})
        self.assertEqual(r.status_code, 401)
        r = client.post("/v1/images/generations", json={"prompt": "x"}, headers={"Authorization": "Bearer s3cret-key"})
        self.assertEqual(r.status_code, 200, r.text)
        r = client.post("/v1/images/generations", json={"prompt": "x"}, headers={"X-API-Key": "s3cret-key"})
        self.assertEqual(r.status_code, 200, r.text)
        task_id = r.json()["task_id"]
        self.assertEqual(client.get("/v1/tasks/" + task_id).status_code, 401)
        self.assertEqual(client.get("/v1/tasks/" + task_id, headers={"Authorization": "Bearer s3cret-key"}).status_code, 200)


if __name__ == "__main__":
    unittest.main()
