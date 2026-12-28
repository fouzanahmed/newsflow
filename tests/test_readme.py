import re
import shlex
from importlib import import_module
from pathlib import Path

from fastapi import FastAPI

README = Path(__file__).resolve().parent.parent / "README.md"


def _documented_uvicorn_args() -> list[str]:
    """Arguments of the one uvicorn command in the README's bash blocks."""
    blocks = re.findall(
        r"^```bash\n(.*?)^```", README.read_text(encoding="utf-8"), re.DOTALL | re.MULTILINE
    )
    commands = [
        line
        for block in blocks
        for line in block.splitlines()
        if line.startswith("uvicorn ")
    ]
    assert len(commands) == 1, f"expected one uvicorn command, found {commands}"
    return shlex.split(commands[0], comments=True)[1:]


def test_documented_run_command_loads_env_file():
    # Nothing in the app reads .env, so without this flag a key put there is ignored.
    args = _documented_uvicorn_args()
    assert "--env-file" in args
    assert args[args.index("--env-file") + 1 :][:1] == [".env"]


def test_documented_run_command_names_importable_app():
    target = _documented_uvicorn_args()[0]
    assert target == "agent.app:app"
    module_name, attribute = target.split(":")
    assert isinstance(getattr(import_module(module_name), attribute), FastAPI)
