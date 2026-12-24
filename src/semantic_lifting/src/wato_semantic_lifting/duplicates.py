"""One mask per object in an image: a second one on the same object is dropped.

perception_2d can track one object twice in a camera. It starts a track where
an object's mask is missing or off, and SAM2 then pulls both masklets onto the
same object, often until the end of the chunk; or a masklet drifts onto a
neighbour that has one. Their masks are then the same pixels, and lifted as two
instances they claim the same points: only one is boxed in each frame, now one,
now the other, and tracking follows two objects.

Which of the two is on its own object is a matter of the images before: when
two masks come to match, the one that stayed where it was keeps the object and
the one that moved there is a visitor. It is dropped in every image where the
two match, and stays the visitor until an image shows the two masks apart, so
a mask that shrinks for an image behind a pole doesn't swap them. Everything
else a drifting masklet showed, before or after, stays its own.

Only masks of one kind of thing (same_kind) repeat each other: a rider's covers
most of the bicycle's, and both are there.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Sequence

from wato_common.artifact_store import local_path, masks_2d_dir
from wato_common.artifacts import ArtifactFormatError
from wato_common.artifacts.masklets import MaskletIndex
from wato_common.geometry.objects import same_kind
from wato_semantic_lifting.frames import ImageMasks, MaskClaim

# Above this a mask has at most one match among disjoint masks (Panoptic
# Quality, Kirillov et al., CVPR 2019): they are the same thing.
SAME_MASK_IOU = 0.5


@dataclass(frozen=True)
class Duplicates:
    """A chunk's masks without the repeated ones. Labels are indices into
    MaskletIndex.records."""

    # (cam_id, camera_seq) -> the masks lifting uses. Every mask is decoded
    # here, once: ~0.35 GB of crops on a 30 s, eight-camera chunk.
    masks: Mapping[tuple[str, int], ImageMasks]
    # (cam_id, camera_seq) -> the labels whose mask there repeats another's.
    dropped: Mapping[tuple[str, int], frozenset[int]]
    # Pairs (ascending) whose masks matched in every image that has both: one
    # object, whichever of them outlives the other.
    pairs: frozenset[tuple[int, int]]


def find_duplicates(masklets: MaskletIndex) -> Duplicates:
    """Every camera's images in time order (camera_seq), before any lifting."""
    records = masklets.records
    classes = [r.cls for r in records]
    images: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for label, r in enumerate(records):
        for seq in r.frames_present:
            images[r.cam_id][seq].append(label)
    masks: dict[tuple[str, int], ImageMasks] = {}
    dropped: dict[tuple[str, int], frozenset[int]] = {}
    pairs: set[tuple[int, int]] = set()
    for cam_id, by_seq in images.items():
        camera = _Camera(classes)
        for seq in sorted(by_seq):
            claims = []
            shapes: dict[tuple[int, ...], str] = {}  # -> a masklet that has it
            for label in by_seq[seq]:  # one full-resolution mask at a time
                mask = masklets.mask(records[label], seq)
                shapes.setdefault(mask.shape, records[label].masklet_id)
                claims.append(MaskClaim.from_mask(label, mask))
            if len(shapes) > 1:
                raise ArtifactFormatError(
                    local_path(masks_2d_dir(masklets.bag_id, masklets.chunk_id)),
                    f"masks of {cam_id} frame {seq} differ in shape: "
                    + ", ".join(f"{m} {shape}" for shape, m in shapes.items()),
                )
            repeats = camera.repeats(claims)
            if repeats:
                dropped[cam_id, seq] = frozenset(repeats)
            masks[cam_id, seq] = ImageMasks(
                mask.shape, tuple(c for c in claims if c.label not in repeats)
            )
        pairs |= camera.matched - camera.unmatched
    return Duplicates(masks, dropped, frozenset(pairs))


class _Camera:
    """One camera's masklets, image by image in time order."""

    def __init__(self, classes: Sequence[str]) -> None:
        self.classes = classes  # per label
        self.matched: set[tuple[int, int]] = set()
        self.unmatched: set[tuple[int, int]] = set()
        self._last: dict[int, MaskClaim] = {}
        self._images: dict[int, int] = defaultdict(int)
        self._host: dict[int, int] = {}  # visitor -> whose object it is on

    def repeats(self, masks: Sequence[MaskClaim]) -> set[int]:
        """The labels of the next image's masks that repeat another's."""
        iou: dict[frozenset[int], float] = {}  # pairs of one kind
        for a, b in combinations(masks, 2):
            if same_kind(self.classes[a.label], self.classes[b.label]):
                iou[frozenset((a.label, b.label))] = a.iou(b)

        def same(a: int, b: int) -> bool:
            return iou.get(frozenset((a, b)), 0.0) > SAME_MASK_IOU

        for visitor, host in list(self._host.items()):
            if iou.get(frozenset((visitor, host))) == 0.0:  # seen apart
                del self._host[visitor]

        here = {m.label for m in masks}

        def own(m: MaskClaim) -> tuple[bool, float, int, int]:
            last = self._last.get(m.label)
            return (
                self._host.get(m.label) not in here,
                last.iou(m) if last is not None else 0.0,
                self._images[m.label],
                -m.label,
            )

        kept: list[int] = []
        dropped: set[int] = set()
        for m in sorted(masks, key=own, reverse=True):
            host = next((k for k in kept if same(m.label, k)), None)
            if host is None:
                kept.append(m.label)
            else:
                dropped.add(m.label)
                self._host[m.label] = host
        for a, b in combinations(sorted(here), 2):
            (self.matched if same(a, b) else self.unmatched).add((a, b))
        for m in masks:
            self._last[m.label] = m
            self._images[m.label] += 1
        return dropped
