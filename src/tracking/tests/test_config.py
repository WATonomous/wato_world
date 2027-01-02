"""tracking's configuration: the shipped YAML and its bounds."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from wato_tracking.config import (
    ComponentConfig,
    ConfirmationConfig,
    FalseVehiclesConfig,
    GapsConfig,
    load_config,
)

CONFIG = Path(__file__).resolve().parents[1] / "config" / "tracking.yaml"


def test_the_shipped_config_loads_with_confirmation_on_at_ms3d_counts():
    c = load_config(str(CONFIG)).confirmation
    assert c.enabled
    assert (
        c.min_confident_vehicle,
        c.min_confident_parked_vehicle,
        c.min_confident_other,
    ) == (7, 3, 1)
    assert c == ConfirmationConfig()


@pytest.mark.parametrize(
    "field",
    ["min_confident_vehicle", "min_confident_parked_vehicle", "min_confident_other"],
)
def test_negative_counts_are_rejected(field):
    with pytest.raises(ValidationError):
        ConfirmationConfig(**{field: -1})


def test_gaps_are_filled_and_unseen_vehicles_go():
    cfg = load_config(str(CONFIG))
    assert (cfg.gaps, cfg.false_vehicles) == (GapsConfig(), FalseVehiclesConfig())
    assert cfg.gaps.enabled and cfg.false_vehicles.enabled


def test_the_shipped_values_are_the_models_own():
    assert load_config(str(CONFIG)) == ComponentConfig()


@pytest.mark.parametrize("key", ["tracker", "min_radius"])
def test_an_unknown_setting_is_rejected(key):
    with pytest.raises(ValidationError):
        ComponentConfig.model_validate({key: {}})
