"""Per-class confidence thresholds for the frozen OV-DEIM-M 768 (VOP #294).

Fitted on the single-view detections of 7,998 clean-data images (no mirrored
view, no fusion) that came from this exact engine.  Matching is per-class and
greedy in score order, so each class's F1(threshold) is an independent prefix
statistic and the thresholds can be optimised per class.  They were shrunk 60%
toward the global operating point (0.45) and the table is centred on 0.43: the
dev replay put this model's single-view optimum at 0.41 while the clean training
split lands at 0.45.

Held-out check (disjoint halves of the 8k split, strict IoU>=0.70 macro-F1):
global 0.45 -> per-class 43.12->43.55 (+0.44) and 41.17->41.54 (+0.37).

Index order matches the engine's frozen vocabulary (vocab.json / CLASSES.json,
0-based).  A class missing from the fitted set keeps DEFAULT_THRESHOLD.
"""

DEFAULT_THRESHOLD = 0.430

THRESHOLDS = (
    0.448, 0.424, 0.412, 0.406, 0.418, 0.472, 0.454, 0.424, 0.382, 0.388,
    0.400, 0.394, 0.430, 0.394, 0.436, 0.460, 0.424, 0.454, 0.388, 0.460,
    0.430, 0.430, 0.430, 0.430, 0.376, 0.388, 0.376, 0.400, 0.436, 0.406,
    0.376, 0.394, 0.388, 0.412, 0.466, 0.442, 0.424, 0.424, 0.460, 0.388,
    0.424, 0.382, 0.394, 0.388, 0.370, 0.484, 0.370, 0.412, 0.460, 0.448,
    0.418, 0.394, 0.406, 0.460, 0.424, 0.424, 0.418, 0.484, 0.418, 0.472,
    0.412, 0.460, 0.484, 0.460, 0.448, 0.388, 0.406, 0.382, 0.478, 0.454,
    0.418, 0.442, 0.478, 0.370, 0.376, 0.406, 0.400, 0.406, 0.430, 0.418,
    0.430, 0.430, 0.430, 0.430, 0.430, 0.430, 0.430, 0.484, 0.436, 0.430,
    0.430, 0.472, 0.430, 0.484, 0.478, 0.430, 0.430, 0.412, 0.430, 0.484,
    0.442, 0.430, 0.370, 0.484, 0.430, 0.478, 0.484, 0.430, 0.430, 0.430,
    0.430, 0.430, 0.430, 0.442, 0.430, 0.424, 0.430, 0.430, 0.430, 0.370,
    0.436, 0.430, 0.406, 0.382, 0.388, 0.430, 0.442, 0.370, 0.442, 0.370,
    0.388, 0.430, 0.472, 0.466, 0.484, 0.466, 0.418, 0.430, 0.478, 0.430,
    0.430, 0.484, 0.484, 0.406, 0.430, 0.472, 0.430, 0.430, 0.406, 0.412,
    0.424, 0.430, 0.430, 0.430, 0.430, 0.388, 0.412, 0.430, 0.418, 0.376,
    0.430, 0.466, 0.484, 0.430, 0.430, 0.430, 0.466, 0.412, 0.430, 0.430,
    0.430, 0.430, 0.430, 0.430, 0.418, 0.466, 0.370, 0.412, 0.382, 0.418,
    0.430, 0.400, 0.412, 0.460, 0.478, 0.442, 0.412, 0.478, 0.430, 0.430,
    0.430, 0.430, 0.430, 0.370, 0.430, 0.430, 0.484, 0.430, 0.430, 0.466,
    0.454, 0.430, 0.430, 0.430, 0.418, 0.412, 0.460, 0.424, 0.472, 0.430,
    0.430, 0.430, 0.484, 0.430, 0.430, 0.430, 0.430, 0.430, 0.430, 0.430,
)
