"""Extraction contracts that run without the original repository or live services."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


class StandaloneTests(unittest.TestCase):
    def test_cli_entrypoints_work_from_an_unrelated_directory(self):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as directory:
            for name in (
                "test_botlhale_voice.py",
                "test_botlhale_voice_async.py",
                "botlhale_token_refresh.py",
            ):
                with self.subTest(name=name):
                    result = subprocess.run(
                        [sys.executable, "-I", str(ROOT / "scripts" / name), "--help"],
                        cwd=directory, env=environment, capture_output=True,
                        text=True, timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("--env-file", result.stdout)

    def test_ui_resolves_only_standalone_utilities(self):
        path = ROOT / ".local" / "botlhale-voice-demo" / "app.py"
        spec = importlib.util.spec_from_file_location("standalone_voice_ui", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        self.addCleanup(sys.modules.pop, spec.name, None)
        spec.loader.exec_module(module)
        self.assertEqual(module.ROOT, ROOT)
        self.assertTrue(Path(module.voice.__file__).is_relative_to(ROOT))
        self.assertTrue(Path(module.async_voice.__file__).is_relative_to(ROOT))
        self.assertFalse(any(name == "backend" or name.startswith("backend.") for name in sys.modules))

    def test_template_contains_only_required_botlhale_settings(self):
        template = ROOT / ".env_example"
        self.assertTrue(template.is_file())
        self.assertEqual(dotenv_values(template, interpolate=False), {
            "BOTHLALE_API_KEY": "",
            "BOTHLALE_API_TOKEN": "",
            "BOTHLALE_ORG_ID": "",
        })

    def test_private_artifacts_are_ignored_but_sources_and_template_are_not(self):
        for name in (".env", ".env.private", ".env_private", "data/log1.txt",
                     ".venv/pyvenv.cfg", ".local/botlhale-voice-demo/.venv/pyvenv.cfg"):
            with self.subTest(name=name):
                result = subprocess.run(
                    ["git", "-C", str(ROOT), "check-ignore", "--quiet", "--", name],
                    capture_output=True, timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
        for name in (".env_example", ".local/botlhale-voice-demo/app.py"):
            with self.subTest(name=name):
                result = subprocess.run(
                    ["git", "-C", str(ROOT), "check-ignore", "--quiet", "--", name],
                    capture_output=True, timeout=10,
                )
                self.assertEqual(result.returncode, 1, result.stderr)

    def test_extracted_transport_preserves_safe_errors_and_closes_connections(self):
        from scripts.botlhale_common import TranslationError, post_json

        for status, body, error in (
            (200, json.dumps({"token": "synthetic-token"}).encode(), None),
            (401, b"PRIVATE_RESPONSE", "HTTP 401"),
            (200, b"PRIVATE_INVALID_JSON", "invalid JSON"),
            (200, b"[]", "expected a JSON object"),
        ):
            with self.subTest(status=status, body=body):
                connection = MagicMock()
                response = connection.getresponse.return_value
                response.status, response.read.return_value = status, body
                factory = MagicMock(return_value=connection)
                if error:
                    with self.assertRaisesRegex(TranslationError, error) as caught:
                        post_json("/auth/generate", {"refresh_token": "synthetic-key"},
                                  connection_factory=factory)
                    self.assertNotIn("PRIVATE", str(caught.exception))
                    if status == 401:
                        self.assertEqual(caught.exception.provider_status, 401)
                else:
                    self.assertEqual(
                        post_json("/auth/generate", {"refresh_token": "synthetic-key"},
                                  connection_factory=factory),
                        {"token": "synthetic-token"},
                    )
                    self.assertNotIn("Authorization", connection.request.call_args.kwargs["headers"])
                factory.assert_called_once_with("api.botlhale.ai", timeout=30)
                connection.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
