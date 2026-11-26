"""Requirements tests for refreshing a bearer token without exposing credentials."""

import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dotenv import dotenv_values

from scripts import botlhale_token_refresh as utility


class TokenRefreshTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True)
        (self.root / ".gitignore").write_text(".env\n.env.*\n!.env.example\n")
        self.env = self.root / ".env"
        self.original = (
            "# Synthetic local settings\nOTHER_SETTING='leave this alone'\n"
            "BOTHLALE_API_KEY='synthetic-refresh-key'\nBOTHLALE_API_TOKEN='old-token'\n"
        )
        self.env.write_text(self.original, encoding="utf-8")

    def test_exchanges_refresh_key_and_updates_only_bearer_token(self):
        with patch.object(utility, "post_json", return_value={"token": "new-bearer-token"}) as post:
            utility.refresh_token(self.env)
        post.assert_called_once_with(
            "/auth/generate", {"refresh_token": "synthetic-refresh-key"}
        )
        self.assertEqual(
            self.env.read_text(encoding="utf-8"),
            self.original.replace("old-token", "new-bearer-token"),
        )

    def test_selected_file_is_authoritative_and_key_is_not_interpolated(self):
        selected = self.root / ".env.active"
        selected.write_text(
            "BOTHLALE_API_KEY='synthetic-${UNCHANGED}'\n", encoding="utf-8"
        )
        with patch.dict(os.environ, {"BOTHLALE_API_KEY": "wrong-shell-key", "UNCHANGED": "bad"}), \
                patch.object(utility, "post_json", return_value={"token": "new-token"}) as post:
            utility.refresh_token(selected)
        post.assert_called_once_with(
            "/auth/generate", {"refresh_token": "synthetic-${UNCHANGED}"}
        )
        self.assertEqual(dotenv_values(selected)["BOTHLALE_API_TOKEN"], "new-token")
        self.assertEqual(self.env.read_text(encoding="utf-8"), self.original)

    def test_repeated_invocations_replace_token_and_keep_refresh_key(self):
        with patch.object(utility, "post_json", side_effect=[
            {"token": "first-token"}, {"token": "second-token"},
        ]) as post:
            utility.refresh_token(self.env)
            utility.refresh_token(self.env)
        self.assertEqual(post.call_count, 2)
        settings = dotenv_values(self.env)
        self.assertEqual(settings["BOTHLALE_API_KEY"], "synthetic-refresh-key")
        self.assertEqual(settings["BOTHLALE_API_TOKEN"], "second-token")

    def test_missing_key_or_file_fails_without_network_or_creation(self):
        for value in ("", "BOTHLALE_API_KEY=\n", "BOTHLALE_API_KEY=' '\n"):
            with self.subTest(value=value):
                self.env.write_text(value)
                with patch.object(utility, "post_json") as post:
                    with self.assertRaisesRegex(utility.TokenRefreshError, "BOTHLALE_API_KEY"):
                        utility.refresh_token(self.env)
                    post.assert_not_called()
                self.assertEqual(self.env.read_text(), value)
        self.env.unlink()
        with patch.object(utility, "post_json") as post:
            with self.assertRaises(utility.TokenRefreshError):
                utility.refresh_token(self.env)
            post.assert_not_called()
        self.assertFalse(self.env.exists())

    def test_invalid_token_leaves_existing_file_unchanged(self):
        for response in ({}, {"token": ""}, {"token": " "}, {"token": 123},
                         {"token": "bad\ntoken"}, {"token": "${INJECTED}"}):
            with self.subTest(response=response), \
                    patch.object(utility, "post_json", return_value=response), \
                    self.assertRaisesRegex(utility.TokenRefreshError, "token"):
                utility.refresh_token(self.env)
            self.assertEqual(self.env.read_text(encoding="utf-8"), self.original)

    def test_provider_failure_leaves_existing_file_unchanged(self):
        with patch.object(
            utility, "post_json", side_effect=utility.TokenRefreshError("HTTP 401")
        ), self.assertRaisesRegex(utility.TokenRefreshError, "401"):
            utility.refresh_token(self.env)
        self.assertEqual(self.env.read_text(encoding="utf-8"), self.original)

    def test_public_and_tracked_files_are_rejected_before_network(self):
        public = self.root / ".env.example"
        public.write_text(self.original)
        with patch.object(utility, "post_json") as post:
            with self.assertRaisesRegex(utility.TokenRefreshError, "ignored"):
                utility.refresh_token(public)
            post.assert_not_called()
        # Simulate an ignore rule added after a private file was already tracked.
        subprocess.run(
            ["git", "-C", str(self.root), "add", "-f", "--", ".env"], check=True
        )
        with patch.object(utility, "post_json") as post:
            with self.assertRaisesRegex(utility.TokenRefreshError, "tracked"):
                utility.refresh_token(self.env)
            post.assert_not_called()

    def test_git_check_failure_fails_closed_without_network(self):
        with patch.object(utility.subprocess, "run", return_value=subprocess.CompletedProcess(
            [], 128, stdout="", stderr="private-git-detail"
        )), patch.object(utility, "post_json") as post:
            with self.assertRaises(utility.TokenRefreshError) as caught:
                utility.refresh_token(self.env)
            self.assertNotIn("private-git-detail", str(caught.exception))
            post.assert_not_called()

    def test_cli_default_and_explicit_env_paths_do_not_print_credentials(self):
        for args, expected in (
            ([], utility.ROOT / ".env"),
            (["--env-file", str(self.env)], self.env),
        ):
            with self.subTest(args=args), patch.object(utility, "refresh_token") as refresh, \
                    patch("sys.stdout", new_callable=io.StringIO) as output:
                self.assertEqual(utility.main(args), 0)
                refresh.assert_called_once_with(expected.resolve())
                self.assertIn("BOTHLALE_API_TOKEN", output.getvalue())
                self.assertNotIn("synthetic-refresh-key", output.getvalue())

    def test_cli_reports_safe_failure_without_success_or_secrets(self):
        for error in (utility.TokenRefreshError("HTTP 401"),
                      OSError("PRIVATE_WRITE_ERROR")):
            with self.subTest(error=type(error).__name__), \
                    patch.object(utility, "refresh_token", side_effect=error), \
                    patch("sys.stdout", new_callable=io.StringIO) as output, \
                    patch("sys.stderr", new_callable=io.StringIO) as errors:
                self.assertEqual(utility.main([]), 1)
                self.assertEqual(output.getvalue(), "")
                self.assertNotIn("PRIVATE_WRITE_ERROR", errors.getvalue())
                self.assertIn("failed", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
