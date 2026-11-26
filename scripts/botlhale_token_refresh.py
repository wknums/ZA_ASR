"""Exchange the Botlhale API key for a bearer token and save it in a private env file."""

import argparse
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values, set_key

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.botlhale_common import TranslationError as TokenRefreshError, post_json
from scripts.botlhale_common import validate_access_token


def _check_private_env(env_file: Path) -> None:
    """Ignore rules alone are insufficient when a file is already tracked."""
    if not env_file.is_file():
        raise TokenRefreshError("The selected environment file must already exist.")
    tracked = subprocess.run(
        ["git", "-C", str(env_file.parent), "ls-files", "--error-unmatch", "--", env_file.name],
        capture_output=True, timeout=10,
    )
    if tracked.returncode == 0:
        raise TokenRefreshError("Refusing to write a bearer token to a tracked file.")
    if tracked.returncode != 1:
        raise TokenRefreshError("Cannot verify environment file tracking; no token was requested.")
    ignored = subprocess.run(
        ["git", "-C", str(env_file.parent), "check-ignore", "--quiet", "--", env_file.name],
        capture_output=True, timeout=10,
    )
    if ignored.returncode != 0:
        raise TokenRefreshError("The environment file must be Git-ignored before saving a token.")


def refresh_token(env_file: Path) -> None:
    """Keep the reusable refresh key; atomically replace only BOTHLALE_API_TOKEN."""
    env_file = env_file.resolve()
    _check_private_env(env_file)
    # Read the selected file, not a stale shell value, and do not expand ${...} in keys.
    settings = dotenv_values(env_file, interpolate=False)
    refresh_key = settings.get("BOTHLALE_API_KEY")
    if not refresh_key or not refresh_key.strip():
        raise TokenRefreshError("Set BOTHLALE_API_KEY in the selected environment file.")
    response = post_json("/auth/generate", {"refresh_token": refresh_key.strip()})
    # Bearer syntax also prevents newline or dotenv interpolation injection.
    token = validate_access_token(response.get("token"))
    saved, _, _ = set_key(env_file, "BOTHLALE_API_TOKEN", token, quote_mode="always")
    if saved is not True:
        raise TokenRefreshError("Could not save BOTHLALE_API_TOKEN in the environment file.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-file", type=Path, default=ROOT / ".env",
        help="Existing ignored, untracked env file (default: repository .env).",
    )
    args = parser.parse_args(argv)
    try:
        refresh_token(args.env_file.resolve())
    except (TokenRefreshError, OSError, UnicodeError, subprocess.SubprocessError) as exc:
        message = str(exc) if isinstance(exc, TokenRefreshError) else type(exc).__name__
        print(f"Token refresh failed: {message}", file=sys.stderr)
        return 1
    print("Updated BOTHLALE_API_TOKEN in the selected environment file. Token not displayed.")
    print("Reload the environment or restart consumers before using the new bearer token.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
