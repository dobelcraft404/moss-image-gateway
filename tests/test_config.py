from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from moss_gateway.config import DEFAULT_PROFILES, GatewayConfig, load_config
from moss_gateway.params import build_request
from moss_gateway.types import GatewayError


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="moss-cfg-"))
        self.root = self.tmp
        self.out = self.tmp / "out"

    def test_defaults_are_portable(self) -> None:
        cfg = load_config(environ={}, root=self.tmp)
        self.assertEqual(cfg.backend, "moss")
        self.assertEqual(cfg.host, "127.0.0.1")
        self.assertEqual(cfg.port, 8765)
        self.assertEqual(cfg.default_profile, "fast")
        self.assertIn("fast", cfg.profiles)
        self.assertEqual(cfg.profiles["fast"]["steps"], 8)
        self.assertEqual(cfg.sync_timeout_seconds, 232.0)
        self.assertEqual(cfg.used_file, "")
        # No machine-specific path is baked into defaults.
        self.assertEqual(cfg.model_dir, "")

    def test_precedence_cli_over_env_over_file_over_defaults(self) -> None:
        (self.root / "config.local.json").write_text(
            json.dumps(
                {
                    "backend": "mock",
                    "port": 9001,
                    "default_profile": "balanced",
                    "output_dir": str(self.out),
                    "mock_delay": 0.0,
                }
            ),
            encoding="utf-8",
        )
        env = {"MOSS_GATEWAY_PORT": "9002", "MOSS_GATEWAY_MOCK_DELAY": "0.25", "MOSS_GATEWAY_PRELOAD": "false"}
        cfg = load_config(environ=env, root=self.root)
        self.assertEqual(cfg.backend, "mock")
        self.assertEqual(cfg.port, 9002)  # env beats file
        self.assertEqual(cfg.default_profile, "balanced")
        self.assertEqual(cfg.mock_delay, 0.25)
        self.assertFalse(cfg.preload)
        self.assertTrue(cfg.used_file.endswith("config.local.json"))

        cfg2 = load_config(cli_overrides={"port": 9003, "default_profile": None}, environ=env, root=self.root)
        self.assertEqual(cfg2.port, 9003)  # CLI beats env
        self.assertEqual(cfg2.default_profile, "balanced")  # None means not supplied

    def test_explicit_config_path_and_missing_file(self) -> None:
        other = self.tmp / "custom.json"
        other.write_text(json.dumps({"backend": "mock", "port": 9111}), encoding="utf-8")
        cfg = load_config(str(other), environ={}, root=self.root)
        self.assertEqual(cfg.port, 9111)
        with self.assertRaises(FileNotFoundError):
            load_config(str(self.tmp / "nope.json"), environ={}, root=self.root)

    def test_unknown_keys_and_profiles_fail_early(self) -> None:
        (self.root / "config.json").write_text(json.dumps({"prot": 1}), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            load_config(environ={}, root=self.root)
        self.assertIn("prot", str(ctx.exception))
        with self.assertRaises(ValueError):
            load_config(cli_overrides={"default_profile": "turbo"}, environ={}, root=self.root)
        with self.assertRaises(ValueError):
            load_config(cli_overrides={"port": 70000}, environ={}, root=self.root)

    def test_profiles_merge_with_defaults(self) -> None:
        (self.root / "config.json").write_text(
            json.dumps({"profiles": {"fast": {"label": "我的快速档", "max_side": 448, "max_pixels": 200704, "steps": 6}}}),
            encoding="utf-8",
        )
        cfg = load_config(environ={}, root=self.root)
        self.assertEqual(cfg.profiles["fast"]["steps"], 6)
        self.assertEqual(cfg.profiles["fast"]["label"], "我的快速档")
        self.assertIn("quality", cfg.profiles)  # untouched defaults stay

    def test_public_dict_masks_api_key(self) -> None:
        cfg = GatewayConfig(api_key="super-secret-value", model_dir="F:/models/MOSS")
        public = cfg.public_dict()
        self.assertEqual(public["api_key"], "***")
        self.assertNotIn("super-secret-value", json.dumps(public))
        self.assertEqual(GatewayConfig().public_dict()["api_key"], "")

    def test_expand_env_vars_in_model_dir(self) -> None:
        import os

        os.environ["MOSS_TEST_ROOT"] = str(self.tmp / "models")
        try:
            cfg = load_config(environ={"MOSS_GATEWAY_MODEL_DIR": "$MOSS_TEST_ROOT/MOSS"}, root=self.root)
            self.assertEqual(Path(cfg.model_dir), (self.tmp / "models" / "MOSS").resolve())
        finally:
            os.environ.pop("MOSS_TEST_ROOT", None)


class ParamsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = GatewayConfig()

    def test_ratio_buckets_follow_profile(self) -> None:
        r = build_request(self.cfg, "cat", profile="fast", size="16:9")
        self.assertEqual((r.width, r.height, r.steps), (512, 288, 8))
        r = build_request(self.cfg, "cat", profile="balanced", size="3:4")
        self.assertEqual((r.width, r.height, r.steps), (576, 768, 16))
        r = build_request(self.cfg, "cat", profile="native", size="1024x1024")
        self.assertEqual((r.width, r.height, r.steps), (1024, 1024, 50))

    def test_explicit_width_height_are_honoured_and_quantized(self) -> None:
        r = build_request(self.cfg, "cat", profile="fast", width=640, height=384)
        self.assertEqual((r.width, r.height, r.steps), (640, 384, 8))
        r = build_request(self.cfg, "cat", width=500, height=333)
        self.assertEqual((r.width, r.height), (496, 336))
        r = build_request(self.cfg, "cat", width=99999, height=99999)
        self.assertEqual((r.width, r.height), (2048, 2048))
        cfg = GatewayConfig(allow_exact_sizes=False)
        r = build_request(cfg, "cat", profile="fast", width=640, height=384)
        self.assertEqual((r.width, r.height), (512, 512))

    def test_quality_alias_and_overrides(self) -> None:
        r = build_request(self.cfg, "cat", quality="high", size="1:1")
        self.assertEqual((r.profile, r.width, r.height, r.steps), ("quality", 1024, 1024, 28))
        r = build_request(self.cfg, "cat", profile="fast", size="1:1", steps=12, seed=42, n=3, guidance_scale=4.5)
        self.assertEqual((r.steps, r.seed, r.n, r.guidance_scale), (12, 42, 3, 4.5))
        r = build_request(self.cfg, "cat", seed=-1)
        self.assertIsNone(r.seed)
        with self.assertRaises(GatewayError):
            build_request(self.cfg, "cat", seed="random")  # only -1 / empty means random

    def test_validation_errors(self) -> None:
        bad_calls = [
            dict(prompt="   "),
            dict(prompt="x", profile="nope"),
            dict(prompt="x", size="wide"),
            dict(prompt="x", size="0:1"),
            dict(prompt="x", width=512),
            dict(prompt="x", width="abc", height=512),
            dict(prompt="x", steps=0),
            dict(prompt="x", steps=81),
            dict(prompt="x", n=0),
            dict(prompt="x", n=9),
            dict(prompt="x", guidance_scale=99),
            dict(prompt="x", shift=0),
            dict(prompt="x", seed=-5),
            dict(prompt="x", strength=1.5, mode="img2img"),
        ]
        for kwargs in bad_calls:
            call = dict(kwargs)
            if call.get("mode") == "img2img":
                from moss_gateway.types import ImageInput

                call["source"] = ImageInput(data=b"x", filename="a.png")
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(GatewayError):
                    build_request(self.cfg, call.pop("prompt"), **call)

    def test_img2img_defaults(self) -> None:
        from moss_gateway.types import ImageInput

        src = ImageInput(data=b"123", filename="ref.png")
        with self.assertRaises(GatewayError):
            build_request(self.cfg, "x", mode="img2img")
        r = build_request(self.cfg, "x", mode="img2img", source=src)
        self.assertEqual(r.mode, "img2img")
        self.assertEqual(r.strength, 0.8)
        self.assertEqual(r.source, src)
        r = build_request(self.cfg, "", mode="img2img", source=src, strength=0.0)
        self.assertEqual(r.strength, 0.0)


if __name__ == "__main__":
    unittest.main()
