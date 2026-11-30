"""The annotator's label classes and how they map onto the pipeline's.

A label's class name is kept as gt_boxes' source_class; its cls is the
pipeline's class (perception_2d's taxonomy) or None for a category outside
it, which evaluation ignores rather than scores as a miss (as the nuScenes
importer does for cones and barriers). IGNORE_REGION is not an object: it
marks an area evaluation leaves out (gt_boxes.ignore_region).

Default sizes (l, w, h, metres) are what a new box starts at before it is
fitted; the vehicle and person sizes are nuScenes' per-class means.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

IGNORE_REGION = "ignore_region"


@dataclass(frozen=True)
class LabelClass:
    name: str
    cls: Optional[str]  # the pipeline's class; None = ignored by evaluation
    color: str
    size: tuple[float, float, float]  # default (l, w, h)
    key: str  # hotkey in the class picker


CLASSES: tuple[LabelClass, ...] = (
    LabelClass("car", "car", "#4fc3f7", (4.63, 1.96, 1.74), "1"),
    LabelClass("truck", "truck", "#ffb74d", (6.94, 2.51, 2.84), "2"),
    LabelClass("bus", "bus", "#ffd54f", (11.0, 2.95, 3.47), "3"),
    LabelClass("pedestrian", "pedestrian", "#81c784", (0.73, 0.67, 1.77), "4"),
    LabelClass("bicycle", "bicycle", "#f06292", (1.70, 0.60, 1.28), "5"),
    LabelClass("motorcycle", "motorcycle", "#ba68c8", (2.11, 0.77, 1.47), "6"),
    LabelClass("trailer", None, "#a1887f", (12.3, 2.90, 3.87), "7"),
    LabelClass("construction_vehicle", None, "#ff8a65", (6.37, 2.85, 3.19), "8"),
    LabelClass("personal_mobility", None, "#4dd0e1", (1.2, 0.6, 1.5), "9"),
    LabelClass("animal", None, "#aed581", (0.9, 0.4, 0.8), ""),
    LabelClass("traffic_cone", None, "#ff7043", (0.41, 0.41, 1.07), ""),
    LabelClass("barrier", None, "#e0e0e0", (2.53, 0.50, 0.98), ""),
    LabelClass("other", None, "#90a4ae", (1.0, 1.0, 1.0), ""),
    LabelClass(IGNORE_REGION, None, "#9e9e9e", (8.0, 8.0, 3.0), "0"),
)
BY_NAME = {c.name: c for c in CLASSES}


def from_pipeline(cls: Optional[str]) -> str:
    """The label class a pipeline class starts as ("other" for None or a
    class the annotator doesn't list)."""
    return cls if cls in BY_NAME and BY_NAME[cls].cls == cls else "other"
