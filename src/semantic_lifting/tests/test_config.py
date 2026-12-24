from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from wato_semantic_lifting.config import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@pytest.mark.parametrize(
    "path", sorted(CONFIG_DIR.glob("*.yaml")), ids=lambda p: p.name
)
def test_shipped_configs_load(path):
    load_config(str(path))


@pytest.mark.parametrize("block", [None, "visibility", "instances"])
def test_a_misspelled_setting_stops_with_its_name(tmp_path, block):
    setting = {"tolerence_m": 1}
    path = tmp_path / "semantic_lifting.yaml"
    path.write_text(yaml.safe_dump({block: setting} if block else setting))
    with pytest.raises(ValidationError, match="tolerence_m"):
        load_config(str(path))
