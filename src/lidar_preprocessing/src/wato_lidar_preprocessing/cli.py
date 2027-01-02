"""Command-line entrypoint for lidar_preprocessing."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import click

from wato_common.progress import configure_tqdm
from wato_lidar_preprocessing.config import load_config
from wato_lidar_preprocessing.pipeline import run as run_pipeline
from wato_lidar_preprocessing.pipeline import run_proposals
from wato_lidar_preprocessing.reduce import (
    reduce_ground_map,
    reduce_static_map,
    reduce_up_to_date,
)

log = logging.getLogger(__name__)

_SLUG = re.compile(r"[^a-zA-Z0-9_]+")


def _resolve_bag_id(value: str) -> str:
    """Accept either a plain bag_id or a bag directory path.

    Mirrors ingest's derive_bag_id / slugify so both of these work:
        --bag NuScenes_v1_0_mini_scene_1100
        --bag data/bags/NuScenes-v1.0-mini-scene-1100/
    """
    p = Path(value)
    if "/" in value or not _SLUG.sub("", p.name) == p.name:
        raw = _SLUG.sub("_", p.name).strip("_") or "bag"
        return raw
    return value


@click.group()
@click.option("--log-level", default="INFO", help="Logging level.")
def main(log_level: str) -> None:
    """LiDAR preprocessing (motion comp, static/dynamic, ground)."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Single live tqdm line on a terminal, silent when output is captured. See
    # wato_common.progress (override with WATO_PROGRESS=on|off).
    configure_tqdm()


@main.command("run")
@click.option("--bag", "bag_id", required=True, help="bag_id or bag path to process.")
@click.option(
    "--chunk", "chunk_id", default=None, help="optional chunk_id; default: all chunks."
)
@click.option(
    "--config",
    "config_path",
    default="/ws/src/lidar_preprocessing/config/lidar_preprocessing.yaml",
)
@click.option(
    "--force",
    "-f",
    "force",
    is_flag=True,
    default=False,
    help=(
        "re-process chunks whose ground.npz already exists, and rebuild the "
        "global maps, IWU and motion proposals even when up to date."
    ),
)
@click.option(
    "--workers",
    "workers",
    default=1,
    type=int,
    help="number of concurrent worker processes (default 1 = sequential).",
)
@click.option(
    "--auto-reduce/--no-auto-reduce",
    "auto_reduce",
    default=True,
    help=(
        "after all chunks finish, automatically run the bag-level reduce "
        "(global_static_map.npz + global_ground.npz). "
        "Disable with --no-auto-reduce when processing chunks in parallel "
        "across multiple machines — run 'reduce' manually once all chunks are done."
    ),
)
@click.option(
    "--two-pass/--no-two-pass",
    "two_pass",
    default=False,
    help=(
        "Off by default. Run classification twice: pass 1 builds a rough "
        "static map, reduce builds the bag-level global_static_map.npz, then "
        "pass 2 re-classifies every chunk with that map as a global-map prior "
        "(a one-time log-odds boost for map-matched voxels — NOT UniLiPs IWU, "
        "which is the separate `iwu` step).  Roughly doubles classify wall "
        "time; improves static recall on long-range structure sparsely "
        "observed in any single chunk."
    ),
)
@click.option(
    "--proposals/--no-proposals",
    "proposals",
    default=True,
    help=(
        "After reduce, run Step E (bag-level UniLiPs IWU → global_iwu.npz) and "
        "Step F (per-chunk recall-oriented motion proposals → "
        "*_motion_proposals.npz + motion_clusters.parquet). On by default. "
        "With --chunk only Step F runs for that chunk. Skipped with "
        "--no-auto-reduce — run `reduce`, `iwu`, `proposals` once every chunk "
        "is done."
    ),
)
@click.option(
    "--accept-existing",
    is_flag=True,
    default=False,
    help="compute nothing: record finished outputs that predate the record of "
    "what made them as made with this config (wato_common.made_from).",
)
def run_cmd(
    bag_id: str,
    chunk_id: str | None,
    config_path: str,
    force: bool,
    workers: int,
    auto_reduce: bool,
    two_pass: bool,
    proposals: bool,
    accept_existing: bool,
) -> None:
    """Run deskew → classify → ground → [reduce → iwu → proposals]."""
    bag_id = _resolve_bag_id(bag_id)
    cfg = load_config(config_path)
    run_pipeline(
        cfg,
        bag_id=bag_id,
        chunk_id=chunk_id,
        force=force,
        workers=workers,
        two_pass=two_pass,
        config_path=config_path,
        accept_existing=accept_existing,
    )
    if accept_existing:
        return
    # Two-pass already built one global_static_map.npz to seed pass 2; we
    # re-reduce here so the final on-disk map reflects pass-2 outputs.
    if auto_reduce and chunk_id is None:
        if not force and reduce_up_to_date(bag_id):
            log.info("auto-reduce: global maps up to date — skipping (use --force)")
        else:
            log.info(
                "auto-reduce: building global_static_map.npz + global_ground.npz ..."
            )
            static_out = reduce_static_map(bag_id, cfg)
            ground_out = reduce_ground_map(bag_id, cfg)
            log.info("auto-reduce complete: %s  %s", static_out, ground_out)

    if proposals:
        if chunk_id is None and not auto_reduce:
            log.info(
                "--no-auto-reduce: skipping iwu + proposals — run `reduce`, `iwu` "
                "and `proposals` once every chunk is done"
            )
        else:
            run_proposals(
                cfg,
                bag_id=bag_id,
                chunk_id=chunk_id,
                force=force,
                workers=workers,
                config_path=config_path,
            )


@main.command("laser-path")
@click.option("--bag", "bag_id", required=True, help="bag_id or bag path.")
@click.option(
    "--config",
    "config_path",
    default="/ws/src/lidar_preprocessing/config/lidar_preprocessing.yaml",
)
@click.option("--workers", "workers", default=1, type=int, help="worker processes.")
@click.option("--force", "-f", is_flag=True, help="make the path again.")
def laser_path_cmd(bag_id: str, config_path: str, workers: int, force: bool) -> None:
    """The path the sweeps agree on, for every later stage to read in place of the
    recorded one, which stays. Needs ingest only, and comes before `run`. Does nothing
    where the config says laser_path: false."""
    from wato_lidar_preprocessing.laser_path import run_laser_path, summary

    report = run_laser_path(
        load_config(config_path), _resolve_bag_id(bag_id), workers, force, config_path
    )
    if report:
        click.echo(json.dumps(report, indent=2))
        click.echo(summary(report))


@main.command("iwu")
@click.option("--bag", "bag_id", required=True, help="bag_id or bag path.")
@click.option(
    "--config",
    "config_path",
    default="/ws/src/lidar_preprocessing/config/lidar_preprocessing.yaml",
)
def iwu_cmd(bag_id: str, config_path: str) -> None:
    """Step E — UniLiPs IWU over global_static_map.npz → global_iwu.npz.

    Needs `reduce` first.
    """
    from wato_lidar_preprocessing.iwu import run_iwu

    bag_id = _resolve_bag_id(bag_id)
    res = run_iwu(load_config(config_path), bag_id)
    click.echo(
        f"IWU evicted {res.n_evicted}/{res.n_map_points} map points over "
        f"{res.n_sweeps_used} sweeps → {res.out_uri}"
    )


@main.command("proposals")
@click.option("--bag", "bag_id", required=True, help="bag_id or bag path.")
@click.option("--chunk", "chunk_id", default=None, help="optional single chunk.")
@click.option(
    "--config",
    "config_path",
    default="/ws/src/lidar_preprocessing/config/lidar_preprocessing.yaml",
)
@click.option(
    "--force",
    "-f",
    "force",
    is_flag=True,
    default=False,
    help="re-run chunks whose motion_clusters.parquet is already up to date.",
)
@click.option("--workers", "workers", default=1, type=int, help="worker processes.")
def proposals_cmd(
    bag_id: str, chunk_id: str | None, config_path: str, force: bool, workers: int
) -> None:
    """Step F — recall-oriented motion proposals per chunk.

    Reads global_iwu.npz when present (run `iwu` first for IWU_EVICTED).
    """
    bag_id = _resolve_bag_id(bag_id)
    run_proposals(
        load_config(config_path),
        bag_id=bag_id,
        chunk_id=chunk_id,
        force=force,
        workers=workers,
        config_path=config_path,
        with_iwu=False,
    )


@main.command("reduce")
@click.option("--bag", "bag_id", required=True, help="bag_id or bag path to reduce.")
@click.option(
    "--config",
    "config_path",
    default="/ws/src/lidar_preprocessing/config/lidar_preprocessing.yaml",
)
def reduce_cmd(bag_id: str, config_path: str) -> None:
    """Merge per-chunk artifacts into bag-level global maps.

    Produces both ``global_static_map.npz`` (downsampled bag-level static
    cloud) and ``global_ground.npz`` (bag-level height grid for queries
    that span chunk boundaries, e.g. SLF L_ground for boxes near chunk
    seams).
    """
    bag_id = _resolve_bag_id(bag_id)
    cfg = load_config(config_path)
    static_out = reduce_static_map(bag_id, cfg)
    click.echo(f"global static map written to {static_out}")
    ground_out = reduce_ground_map(bag_id, cfg)
    click.echo(f"global ground map written to {ground_out}")


@main.command("viz")
@click.option("--bag", "bag_id", required=True, help="bag_id or bag path.")
@click.option(
    "--chunk",
    "chunk_id",
    default=None,
    help="chunk_id to visualize (default: all chunks).",
)
@click.option(
    "--sweep",
    "sweep_id",
    default=None,
    type=int,
    help="Write one classified sweep instead of the accumulated chunk.",
)
@click.option(
    "--layer",
    default="classification",
    type=click.Choice(
        ["classification", "proposals", "dynamic", "static", "ground", "global"]
    ),
    help=(
        "Artifact to visualize. `proposals` = Step F motion proposals (html "
        "backend, chunk-level). Native backends require dynamic/static/ground/global."
    ),
)
@click.option(
    "--backend",
    default="html",
    type=click.Choice(["html", "web", "auto", "open3d", "plotly", "matplotlib"]),
    help=(
        "html writes a standalone browser viewer (default); web starts a local "
        "server; auto/open3d/plotly/matplotlib use the legacy layer viewer."
    ),
)
@click.option(
    "--export",
    "export_format",
    default=None,
    type=click.Choice(["ply"]),
    help="Export visualization data for external tools instead of opening a viewer.",
)
@click.option(
    "--out",
    "out_path",
    default=None,
    help=(
        "Output file or directory for --backend html or --export. "
        "Defaults under <chunk>/viz/."
    ),
)
@click.option("--host", default="127.0.0.1", help="Host for --backend web.")
@click.option("--port", default=8765, type=int, help="Port for --backend web.")
@click.option(
    "--open/--no-open",
    "open_after_write",
    default=False,
    help="Open generated HTML in the default browser.",
)
@click.option(
    "--color",
    default="height",
    type=click.Choice(["height", "sweep_id", "intensity"]),
    help="Initial color mode for native layer viewers.",
)
@click.option("--point-size", default=2.0, type=float, help="Native marker size.")
@click.option(
    "--max-points",
    default=2_000_000,
    type=int,
    help="Native viewer point cap (0 = no cap).",
)
def viz_cmd(
    bag_id: str,
    chunk_id: str | None,
    sweep_id: int | None,
    layer: str,
    backend: str,
    export_format: str | None,
    out_path: str | None,
    host: str,
    port: int,
    open_after_write: bool,
    color: str,
    point_size: float,
    max_points: int,
) -> None:
    """Visualize static/dynamic classification and pipeline artifacts."""
    from wato_common.artifact_store import chunks_index_path
    from wato_common.io.parquet_io import read_rows

    bag_id = _resolve_bag_id(bag_id)

    def selected_chunks() -> list[str]:
        if chunk_id is not None:
            return [chunk_id]
        return [row["chunk_id"] for row in read_rows(chunks_index_path(bag_id))]

    if export_format is not None:
        if layer != "classification":
            raise click.ClickException("--export supports --layer classification only")
        from wato_lidar_preprocessing.viz_export import export_ply

        chunk_ids = selected_chunks()
        for cid in chunk_ids:
            target = out_path
            if out_path is not None and len(chunk_ids) > 1:
                target = str(Path(out_path) / cid)
            written = export_ply(bag_id, cid, sweep_id=sweep_id, out_path=target)
            click.echo(f"exported {written}")
        return

    if backend == "web":
        if layer != "classification":
            raise click.ClickException(
                "--backend web supports --layer classification only"
            )
        if chunk_id is None:
            raise click.ClickException("--backend web requires --chunk")
        if sweep_id is not None:
            raise click.ClickException("--backend web is chunk-level; omit --sweep")
        if open_after_write:
            raise click.ClickException("--open is only supported by --backend html")
        from wato_lidar_preprocessing.web_viz import serve_web_viz

        serve_web_viz(bag_id, chunk_id, host=host, port=port)
        return

    if backend == "html":
        if layer not in ("classification", "proposals"):
            raise click.ClickException(
                "--backend html supports --layer classification or proposals"
            )
        if layer == "proposals" and sweep_id is not None:
            raise click.ClickException("--layer proposals is chunk-level; omit --sweep")
        from wato_common.viz.point_cloud_html import open_html_file
        from wato_lidar_preprocessing.html_viz import write_html_viewer

        chunk_ids = selected_chunks()
        for cid in chunk_ids:
            target = out_path
            if out_path is not None and len(chunk_ids) > 1:
                target = str(Path(out_path) / cid)
            written = write_html_viewer(
                bag_id, cid, sweep_id=sweep_id, out_path=target, layer=layer
            )
            click.echo(f"wrote {written}")
            if open_after_write:
                if open_html_file(written):
                    click.echo(f"opened {written.resolve()}")
                else:
                    click.echo(
                        f"could not open automatically; open {written.resolve()}"
                    )
        return

    if open_after_write:
        raise click.ClickException("--open is only supported by --backend html")
    if sweep_id is not None:
        raise click.ClickException(
            "--sweep is only supported by --backend html or --export"
        )
    if layer in ("classification", "proposals"):
        raise click.ClickException(
            "native backends require --layer dynamic, static, ground, or global"
        )

    from wato_lidar_preprocessing.viz import viz_chunk, viz_global_static_map

    opts = dict(
        color=color, backend=backend, point_size=point_size, max_points=max_points
    )
    if layer == "global":
        try:
            viz_global_static_map(bag_id, **opts)
        except FileNotFoundError:
            click.echo("global_static_map.npz not found (run 'reduce' first)")
        return

    for cid in selected_chunks():
        if layer == "ground":
            viz_chunk(bag_id, cid, layer="ground")
        else:
            viz_chunk(bag_id, cid, layer=layer, **opts)


if __name__ == "__main__":
    main()
