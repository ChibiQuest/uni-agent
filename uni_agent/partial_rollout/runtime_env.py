"""Prepare a private Ray runtime env with the development copy first on PYTHONPATH."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import yaml


def prepare_runtime_env(source: str, destination: str, repo_root: str):
    with open(source, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("runtime env must be a mapping")
    env_vars = config.setdefault("env_vars", {})
    if not isinstance(env_vars, dict):
        raise ValueError("runtime env env_vars must be a mapping")
    repo_root = str(Path(repo_root).resolve())
    old_path = env_vars.get("PYTHONPATH", "")
    env_vars["PYTHONPATH"] = repo_root + (":" + old_path if old_path else "")
    target = Path(destination)
    if Path(source).resolve() == target.resolve():
        raise ValueError("destination must not overwrite the source runtime env")
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Runtime env can contain credentials. Never print it or add it to Git.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(config, stream)
        os.chmod(temporary, 0o600)
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--repo-root", required=True)
    args = parser.parse_args()
    prepare_runtime_env(args.source, args.destination, args.repo_root)


if __name__ == "__main__":
    main()
