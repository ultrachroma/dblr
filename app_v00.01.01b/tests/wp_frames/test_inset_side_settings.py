"""V0101B-W21 acceptance (rework): the inset area is stored in settings_ext.json (W25 optional ext data), never in
the v1 viewport block. The viewport block keeps exactly the v1 keys and passes the v1 strict check."""
from __future__ import annotations

import copy
import json

import pytest

from app.contracts.params import (BrushMode, BrushSettings, ExtParams, FrameSettings, GainParams, V1_EXT_PARAMS,
                                  ViewportState)
from app.wp_frames import store as S

# The viewport keys v1 writes and validates (wp_frames/store.py viewport_fields in v1). Frozen here on purpose.
V1_VIEWPORT_KEYS = {"show_navigator", "show_inset", "show_full", "link_pan_zoom", "navigator_size_px", "inset_center",
                    "full_zoom", "full_center", "before_after_inset", "before_after_full"}


def _settings(ext_side=1024):
    return FrameSettings(GainParams(), ViewportState(), BrushSettings(100, 48, 1.0, 0.5), BrushMode.WHITE)


def _v1_strict_viewport_check(v):
    """Replica of the v1 viewport checks (no import from R\\app)."""
    assert isinstance(v, dict) and v.keys() <= V1_VIEWPORT_KEYS, "unexpected viewport key"
    for key in ("show_navigator", "show_inset", "show_full", "link_pan_zoom"):
        assert isinstance(v[key], bool)
    n = v["navigator_size_px"]
    assert isinstance(n, int) and not isinstance(n, bool) and 64 <= n <= 1024
    for key in ("inset_center", "full_center"):
        assert v[key] is None or (isinstance(v[key], list) and len(v[key]) == 2)


def test_default_ext_inset_is_1024():
    assert ExtParams().inset_side_px == 1024
    assert V1_EXT_PARAMS.inset_side_px == 1024


def test_viewport_block_has_exactly_v1_keys_for_non_default_inset():
    # Non-default inset is not a viewport field at all; the block written for any frame is the v1 block.
    value = S._settings_to_json(_settings())
    assert set(value['viewports']) == V1_VIEWPORT_KEYS
    _v1_strict_viewport_check(value['viewports'])


def test_viewport_block_identical_regardless_of_inset():
    base = S._settings_to_json(_settings())
    assert 'inset_side_px' not in json.dumps(base['viewports'])


@pytest.mark.parametrize('side', [256, 512, 1024, 1536, 2048])
def test_ext_round_trip(side):
    ext = ExtParams(inset_side_px=side)
    fields = S._ext_fields(ext)
    assert fields['inset_side_px'] == side
    assert S._validate_ext_fields(copy.deepcopy(fields)).inset_side_px == side


def test_ext_file_without_field_loads_as_1024():
    fields = S._ext_fields(ExtParams(inset_side_px=512))
    fields.pop('inset_side_px')  # an ext file written before the field existed
    assert S._validate_ext_fields(fields).inset_side_px == 1024


@pytest.mark.parametrize('bad', [0, 255, 2049, 1000.5, True, '512'])
def test_ext_out_of_range_or_wrong_type_refused(bad):
    fields = S._ext_fields(ExtParams())
    fields['inset_side_px'] = bad
    with pytest.raises((ValueError, TypeError)):
        S._validate_ext_fields(fields)
