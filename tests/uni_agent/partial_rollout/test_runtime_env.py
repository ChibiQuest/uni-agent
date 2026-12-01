import json
import stat

import pytest

from uni_agent.partial_rollout.runtime_env import prepare_runtime_env

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def test_runtime_env_preserves_settings_but_loads_new_code_first(tmp_path, capsys):
    source = tmp_path / "original.yaml"
    source.write_text("env_vars:\n  PYTHONPATH: /original\n  TEST_TOKEN: example-only\n", encoding="utf-8")
    original = source.read_bytes()
    target = tmp_path / "private" / "runtime.json"
    prepare_runtime_env(str(source), str(target), str(tmp_path / "new"))
    data = json.loads(target.read_text())
    assert data["env_vars"]["PYTHONPATH"] == f"{tmp_path}/new:/original"
    assert data["env_vars"]["TEST_TOKEN"] == "example-only"
    assert source.read_bytes() == original
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert "example-only" not in capsys.readouterr().out
    with pytest.raises(ValueError, match="overwrite"):
        prepare_runtime_env(str(source), str(source), str(tmp_path))
