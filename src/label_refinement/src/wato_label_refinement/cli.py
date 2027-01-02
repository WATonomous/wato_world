"""Command-line entrypoint for label_refinement."""

from __future__ import annotations

import logging

import click

from wato_label_refinement.config import load_config

# Python's default WARNING level would drop every log.info (per-chunk progress).
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

_DEFAULT_CONFIG = "/ws/src/label_refinement/config/label_refinement.yaml"


@click.group()
def main() -> None:
    """Training-free track refinement: one box per parked track, one size and
    a smoothed path per moving track."""


@main.command("run")
@click.option("--bag", "bag_id", required=True, help="bag_id to process.")
@click.option("--config", "config_path", default=_DEFAULT_CONFIG)
@click.option(
    "--force", is_flag=True, default=False, help="re-run even if refined labels exist."
)
@click.option(
    "--accept-existing",
    is_flag=True,
    default=False,
    help="compute nothing: record finished outputs that predate the record of "
    "what made them as made with this config (wato_common.made_from).",
)
def run_cmd(bag_id: str, config_path: str, force: bool, accept_existing: bool) -> None:
    cfg = load_config(config_path)
    from wato_label_refinement.pipeline import run as run_pipeline

    run_pipeline(
        cfg,
        bag_id=bag_id,
        force=force,
        config_path=config_path,
        accept_existing=accept_existing,
    )


@main.command("measure-noise")
@click.option("--bag", "bag_ids", required=True, multiple=True, help="a tracked bag.")
@click.option("--config", "config_path", default=_DEFAULT_CONFIG)
@click.option(
    "--leave-out",
    multiple=True,
    metavar="BAG:CHUNK",
    help="a chunk whose instants give nothing, to judge the values on.",
)
@click.option("--out", required=True, help="the file to write (estimate.noise).")
def measure_noise_cmd(bag_ids, config_path, leave_out, out) -> None:
    """Measure how far off a scanner's returns and the detector and masks beside
    it are, from the tracks of recordings made with it."""
    cfg = load_config(config_path)
    if not cfg.estimate.enabled:
        raise click.UsageError(f"{config_path} has estimate.enabled: false")
    from wato_label_refinement.pipeline import measure_noise

    split = [tuple(x.rpartition(":")[::2]) for x in leave_out]
    if any(not bag for bag, _ in split):
        raise click.UsageError("--leave-out takes BAG:CHUNK")
    measure_noise(cfg, bag_ids, out, split)


if __name__ == "__main__":
    main()
