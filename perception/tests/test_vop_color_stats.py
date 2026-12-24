"""vop colour statistics: per-box and per-frame RGB/HSV means, variances, labels."""
from __future__ import annotations

import numpy as np
import pytest

from vision_stubs import PERCEPTION_ROOT  # noqa: F401  (installs ROS stubs, sets sys.path)

cv2 = pytest.importorskip("cv2")

from plugins.vop import (_BRIGHTNESS_NAMES, _HUE_NAMES,  # noqa: E402
                         _SATURATION_NAMES, color_block, color_name,
                         color_stats, color_triple, dominant_brightness,
                         dominant_hue, dominant_saturation)


def _solid(bgr, h=40, w=60):
    return np.full((h, w, 3), bgr, dtype=np.uint8)


def test_frame_stats_have_twelve_numbers_and_labels():
    stats = color_stats(_solid((0, 0, 255)))          # pure red in BGR
    assert stats["rgb_mean"] == [255.0, 0.0, 0.0]
    assert stats["rgb_var"] == [0.0, 0.0, 0.0]
    assert len(stats["hsv_mean"]) == 3 and len(stats["hsv_var"]) == 3
    assert stats["dominant_hue"] == "red"
    assert stats["dominant_saturation"] == "vivid"
    assert stats["dominant_brightness"] == "white"
    assert stats["color_name"] == "bright red"


def test_box_stats_crop_only_the_box():
    frame = _solid((0, 0, 0), 100, 100)               # black frame
    frame[20:40, 30:60] = (255, 0, 0)                 # a blue patch
    inside = color_stats(frame, (30, 20, 60, 40))
    assert inside["dominant_hue"] == "blue"
    assert inside["rgb_mean"] == [0.0, 0.0, 255.0]
    whole = color_stats(frame)
    assert whole["dominant_brightness"] == "black"
    assert whole["rgb_var"][2] > 0                    # blue channel varies across the frame


def test_box_is_clamped_to_frame_and_empty_box_returns_nothing():
    frame = _solid((0, 255, 0), 50, 50)               # green
    assert color_stats(frame, (-10, -10, 500, 500))["dominant_hue"] == "green"
    assert color_stats(frame, (10, 10, 10, 10)) == {}


def test_brightness_separates_lit_from_dark():
    dark = color_stats(_solid((15, 15, 15)))
    lit = color_stats(_solid((220, 220, 220)))
    assert dark["hsv_mean"][2] < 60 and dark["color_name"] == "black"
    assert lit["hsv_mean"][2] > 200 and lit["color_name"] == "white"


@pytest.mark.parametrize("h,name", [
    (3, "red"), (12, "orange"), (24, "yellow"), (36, "lime"), (55, "green"),
    (78, "teal"), (90, "cyan"), (104, "azure"), (118, "blue"), (134, "violet"),
    (148, "magenta"), (162, "pink"), (176, "red")])
def test_twelve_hue_bins(h, name):
    assert dominant_hue(h, 200, 200) == name


@pytest.mark.parametrize("v,name", [
    (10, "black"), (50, "dark"), (90, "dim"), (130, "medium"), (180, "bright"), (230, "white")])
def test_six_brightness_levels(v, name):
    assert dominant_brightness(v) == name


@pytest.mark.parametrize("s,name", [(10, "gray"), (50, "muted"), (150, "vivid")])
def test_three_saturation_levels(s, name):
    assert dominant_saturation(s) == name


def test_low_saturation_is_neutral_and_named_by_brightness():
    assert dominant_hue(60, 10, 120) == "neutral"
    assert color_name(60, 10, 20) == "black"
    assert color_name(60, 10, 60) == "dark gray"
    assert color_name(60, 10, 120) == "gray"
    assert color_name(60, 10, 180) == "light gray"
    assert color_name(60, 10, 230) == "white"


def test_color_name_prefixes_brightness_for_hues():
    assert color_name(118, 200, 50) == "dark blue"
    assert color_name(118, 200, 130) == "blue"
    assert color_name(118, 200, 210) == "bright blue"


# ── the streamed triple ───────────────────────────────────────────────────────
#
# The stream carries `color_triple`, not `color_name`. These tests exist to pin
# the one fact that decision rests on — the triple loses nothing `color_name`
# keeps, and keeps a great deal `color_name` loses — because it is not obvious
# from reading either function, and getting it backwards costs 73% of the
# colour information for no saving.


def _bucket_probe_values(table, ceiling):
    """One value inside every bucket of a table, plus the boundaries themselves.

    Sweeping a coarse grid would very likely hit every bucket, but "very likely"
    is not what a test should rest on when the tables can be edited. Derived
    from the tables so a new colour name is covered the day it is added.
    """
    values = {0, ceiling - 1}
    for upper, _name in table:
        for probe in (upper - 1, upper, upper + 1):
            if 0 <= probe < ceiling:
                values.add(probe)
    return sorted(values)


_HUES = _bucket_probe_values(_HUE_NAMES, 180)
_SATS = _bucket_probe_values(_SATURATION_NAMES, 256)
_VALS = _bucket_probe_values(_BRIGHTNESS_NAMES, 256)


def _all_triples():
    for h in _HUES:
        for s in _SATS:
            for v in _VALS:
                yield h, s, v


def test_color_name_is_recoverable_from_the_triple():
    """The whole reason the stream may drop `color_name` and keep the triple.

    If this ever fails, the stream has started losing something and
    `publish_color: name` is no longer a lossless trade.
    """
    def rebuild(brightness, _saturation, hue):
        if hue == "neutral":
            return {"black": "black", "dark": "dark gray", "dim": "gray",
                    "medium": "gray", "bright": "light gray",
                    "white": "white"}[brightness]
        if brightness in ("black", "dark"):
            return f"dark {hue}"
        if brightness in ("bright", "white"):
            return f"bright {hue}"
        return hue

    for h, s, v in _all_triples():
        assert rebuild(*color_triple(h, s, v).split(" ")) == color_name(h, s, v)


def test_the_triple_draws_distinctions_color_name_throws_away():
    """The other direction — and the size of the gap.

    `color_name` never consults saturation and flattens six brightness levels
    into three prefixes, so it is strictly coarser. The exact counts are
    asserted as an inequality with a healthy margin rather than as 150 and 41:
    adding a hue should not break this test, but collapsing the triple to
    `color_name`'s resolution should.
    """
    triples = {color_triple(h, s, v) for h, s, v in _all_triples()}
    names = {color_name(h, s, v) for h, s, v in _all_triples()}
    assert len(triples) > 2 * len(names)


def test_the_triple_is_three_space_separated_tokens():
    """Consumers split on spaces, so no label may ever contain one."""
    for h, s, v in _all_triples():
        parts = color_triple(h, s, v).split(" ")
        assert len(parts) == 3
        assert parts == [dominant_brightness(v), dominant_saturation(s),
                         dominant_hue(h, s, v)]


def test_neutral_and_gray_always_come_together():
    """Both are the same `s < 25` test, so the pair is redundant by
    construction — emitted anyway to keep the token count fixed at three.
    Pinned because a future change to either threshold alone would silently
    produce "vivid neutral", which reads like a bug in the detector."""
    for h, s, v in _all_triples():
        _brightness, saturation, hue = color_triple(h, s, v).split(" ")
        assert (hue == "neutral") == (saturation == "gray")


# ── 64-row chunked float64 exact-parity tests ────────────────────────────────

def _ref_color_stats_f64(region):
    rgb = region[:, :, ::-1].reshape(-1, 3).astype(np.float64)
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float64)
    rgb_mean, rgb_var = rgb.mean(axis=0), rgb.var(axis=0)
    hsv_mean, hsv_var = hsv.mean(axis=0), hsv.var(axis=0)
    h, sat, val = (float(v) for v in hsv_mean)
    return {
        "rgb_mean": [round(float(v), 1) for v in rgb_mean],
        "rgb_var": [round(float(v), 1) for v in rgb_var],
        "hsv_mean": [round(float(v), 1) for v in hsv_mean],
        "hsv_var": [round(float(v), 1) for v in hsv_var],
        "dominant_hue": dominant_hue(h, sat, val),
        "dominant_saturation": dominant_saturation(sat),
        "dominant_brightness": dominant_brightness(val),
        "color_name": color_name(h, sat, val),
    }


def _ref_color_block_name_f64(region):
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float64)
    h, s, v = (float(x) for x in hsv.mean(axis=0))
    return {"color": color_triple(h, s, v), "brightness": round(v, 1)}


@pytest.mark.parametrize("shape", [
    (1, 1),
    (63, 17),
    (64, 31),
    (65, 33),
    (129, 77),
    (1080, 1920),
    (2160, 3840),
])
def test_chunked_color_stats_and_block_match_full_roi_float64(shape):
    """64-row chunked float64 calculation must match full-ROI float64 across
    edge heights (1, 63, 64, 65), odd widths, 1080p, and 4K frames."""
    h, w = shape
    rng = np.random.default_rng(h * 10007 + w)
    frame = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)

    assert color_stats(frame) == _ref_color_stats_f64(frame)
    assert color_block(frame, (0, 0, w, h), "name") == _ref_color_block_name_f64(frame)
    assert color_block(frame, (0, 0, w, h), "full") == {"color": _ref_color_stats_f64(frame)}
    assert color_block(frame, (0, 0, w, h), "off") == {}


def test_chunked_color_stats_preserves_saturated_gray_and_hue_wraparound_red():
    """Verify saturated, neutral gray, and red hue-wraparound patches (H≈0 and H≈179)."""
    # Saturated vivid blue patch across chunk boundary (130 rows)
    vivid = _solid((240, 20, 10), 130, 51)
    assert color_stats(vivid) == _ref_color_stats_f64(vivid)
    assert color_block(vivid, (0, 0, 51, 130), "name") == _ref_color_block_name_f64(vivid)

    # Neutral gray gradient across chunk boundary
    gray_col = np.linspace(40, 200, 131, dtype=np.uint8)[:, None, None]
    gray = np.broadcast_to(gray_col, (131, 47, 3)).copy()
    assert color_stats(gray) == _ref_color_stats_f64(gray)
    assert color_block(gray, (0, 0, 47, 131), "name") == _ref_color_block_name_f64(gray)

    # Hue-wraparound red: top half orange-red (H≈3), bottom half crimson-red (H≈176)
    wrap_red = np.empty((130, 65, 3), dtype=np.uint8)
    wrap_red[:65] = (0, 25, 255)   # BGR -> H ≈ 3
    wrap_red[65:] = (35, 0, 255)   # BGR -> H ≈ 176
    assert color_stats(wrap_red) == _ref_color_stats_f64(wrap_red)
    assert color_block(wrap_red, (0, 0, 65, 130), "name") == _ref_color_block_name_f64(wrap_red)


@pytest.mark.parametrize("level_v,expected_brightness", [
    (30, "dark"),
    (110, "medium"),
    (200, "white"),
])
@pytest.mark.parametrize("shape", [
    (64, 49),
    (49, 64),
    (65, 49),
    (129, 49),
    (1080, 1920),
    (2160, 3840),
])
def test_exact_channel_sum_avoids_boundary_drift_for_name_and_full(level_v, expected_brightness, shape):
    """Exact float64 channel sums must never drift 30 -> 29.999999999999996 (or
    110/200) across chunk boundaries, keeping `name` and `full` 100% consistent."""
    h, w = shape
    frame = _solid((level_v, level_v, level_v), h=h, w=w)

    full = color_stats(frame)
    ref_full = _ref_color_stats_f64(frame)
    assert full == ref_full
    assert full["dominant_brightness"] == expected_brightness
    assert full["hsv_mean"][2] == float(level_v)

    streamed = color_block(frame, (0, 0, w, h), "name")
    ref_streamed = _ref_color_block_name_f64(frame)
    assert streamed == ref_streamed
    assert streamed["color"].split(" ")[0] == expected_brightness
    assert streamed["brightness"] == float(level_v)


def test_empty_frame_and_out_of_bounds_boxes_return_empty_without_nan():
    """Empty height/width frames and boxes strictly past right/bottom edges must
    return {} rather than raising ZeroDivisionError/NaN or clamping to last pixel."""
    assert color_stats(np.zeros((0, 10, 3), dtype=np.uint8)) == {}
    assert color_stats(np.zeros((10, 0, 3), dtype=np.uint8)) == {}
    assert color_block(np.zeros((0, 10, 3), dtype=np.uint8), None, "name") == {}
    assert color_block(np.zeros((10, 0, 3), dtype=np.uint8), (0, 0, 5, 5), "name") == {}

    frame = _solid((0, 0, 255), h=50, w=60)
    # Completely past right edge or bottom edge -> must NOT clamp to column 59 / row 49
    assert color_stats(frame, (60, 10, 80, 30)) == {}
    assert color_stats(frame, (120, 10, 150, 30)) == {}
    assert color_stats(frame, (10, 50, 30, 80)) == {}
    assert color_stats(frame, (10, 100, 30, 150)) == {}
    assert color_block(frame, (120, 10, 150, 30), "name") == {}
    assert color_block(frame, (10, 100, 30, 150), "name") == {}
    # Completely past left / top edge
    assert color_stats(frame, (-30, 10, -5, 30)) == {}
    assert color_stats(frame, (10, -30, 30, -5)) == {}
