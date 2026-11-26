"""Verify the Git Bash launcher without starting the Streamlit server."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


LAUNCHER = Path(__file__).with_name("run.sh")
GIT = Path(shutil.which("git"))
BASH = GIT.parent.parent / "bin" / "bash.exe" if os.name == "nt" else Path(shutil.which("bash"))


class BashLauncherTests(unittest.TestCase):
    def test_runs_local_python_with_same_streamlit_options_from_another_directory(self):
        with tempfile.TemporaryDirectory(prefix="voice demo ") as name:
            root = Path(name)
            shutil.copyfile(LAUNCHER, root / "run.sh")
            python = root / ".venv" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\nexit 23\n', encoding="utf-8")
            python.chmod(0o755)
            result = subprocess.run(
                [str(BASH), str(root / "run.sh")], cwd=root.parent,
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 23, result.stderr)
            args = result.stdout.splitlines()
            self.assertEqual(args[:3], ["-m", "streamlit", "run"])
            self.assertTrue(args[3].endswith(f"/{root.name}/app.py"), args[3])
            self.assertEqual(args[4:], [
                "--server.address", "127.0.0.1", "--server.port", "8501",
                "--browser.gatherUsageStats", "false",
            ])

    def test_missing_local_environment_reports_error(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            shutil.copyfile(LAUNCHER, root / "run.sh")
            result = subprocess.run(
                [str(BASH), str(root / "run.sh")], capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Python", result.stderr)


if __name__ == "__main__":
    unittest.main()
