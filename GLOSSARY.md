# wato_world

Offline 3D auto-labelling: recorded drives in, 3D box labels for training out.

## Scoring

**Symptom profile**:
The errors a person reviewing an output's boxes would see (flips, false positives by kind, jitter, overlaps, identity switches), measured the same way for proposals, tracks and refined labels.
_Avoid_: quality report, metrics summary

**Front**:
The end of a box its heading points to. A box *declares* a front when its heading claims which end that is; otherwise only its axis means anything.
_Avoid_: direction, orientation

**Flip**:
A box whose heading is more than 90° from the object's, so its front points nearer the object's back.
_Avoid_: wrong orientation, 180° error

**Jitter**:
The change, from one frame to the next, of a box's error about the object it labels. A box off by a constant has none.
_Avoid_: noise, wobble

**Overlap**:
Two boxes of different objects at one instant that share more of the smaller one's footprint than real objects of that class do.
_Avoid_: duplicate (a duplicate is one cause of an overlap)

**Dupe / Loc / Bkg**:
TIDE's kinds of false positive: a second box on an object already labelled; a box near an object but too far off to count as it; a box with no object near it.
_Avoid_: phantom (say Bkg)
