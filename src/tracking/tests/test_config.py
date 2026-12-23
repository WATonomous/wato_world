"""tracking's configuration: the shipped YAML and its bounds."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from wato_tracking.config import (
    AssociationConfig,
    ConfirmationConfig,
    ExistenceConfig,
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


def test_the_association_class_gate_is_opt_in():
    # A flickering upstream class breaks tracks (docs/tracking_measurements.md,
    # "Class gate"); the YAML and the model default must agree on it.
    assert load_config(str(CONFIG)).association.class_consistent is False
    assert AssociationConfig().class_consistent is False


@pytest.mark.parametrize(
    "field",
    ["min_confident_vehicle", "min_confident_parked_vehicle", "min_confident_other"],
)
def test_negative_counts_are_rejected(field):
    with pytest.raises(ValidationError):
        ConfirmationConfig(**{field: -1})


def test_gaps_are_filled_and_existence_is_opt_in():
    cfg = load_config(str(CONFIG))
    assert (cfg.gaps, cfg.existence) == (GapsConfig(), ExistenceConfig())
    assert cfg.gaps.enabled and not cfg.existence.enabled
