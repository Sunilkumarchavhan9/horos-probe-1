# P62.3.2 Geometry Deserialization Parity Report

## Root Cause

In `Research-002/src/world_model_vnext/contact_tokens.py`, `ContactToken.__post_init__()` resolves an omitted (`None`) `coordinate_frame` to `CoordinateFrame.OBJECT_ORIGIN` only when:
- `geometry_validity == GeometryValidity.VALID_MEASURED`,
- `contact_position` is finite, and
- `contact_position` is non-zero (`not np.allclose(pos_arr, 0.0, atol=1e-12)`).

Otherwise, an omitted `coordinate_frame` resolves to `CoordinateFrame.UNKNOWN`.

Previously, `ContactToken.from_dict()` duplicated frame defaulting and assigned `CoordinateFrame.OBJECT_ORIGIN` whenever `gv == GeometryValidity.VALID_MEASURED`, even when `contact_position == [0.0, 0.0, 0.0]`.

## Fix Applied

`ContactToken.from_dict()` now passes `None` when `has_pos` is `True` and `coordinate_frame` is omitted in the payload:

```python
cf_raw = payload.get("coordinate_frame") if has_pos else None
cf = CoordinateFrame(cf_raw) if cf_raw is not None else (None if has_pos else CoordinateFrame.UNKNOWN)
```

This delegates v1.1.0 omitted-frame resolution to `ContactToken.__post_init__()`, ensuring a single source of truth across direct construction and dictionary deserialization.

## Verification

Verified in `Research-002/tests/test_p62_3_2_final_integrity.py` (`TestP6232ContactTokenFromDictFrameParity`):
- Exact equality between `ContactToken(...)` and `ContactToken.from_dict(...)` for both zero and non-zero `VALID_MEASURED` positions with omitted `coordinate_frame`.
- Zero `VALID_MEASURED` with omitted frame resolves to `CoordinateFrame.UNKNOWN` and is excluded (`valid_mask[0] == False`) by `extract_com_relative_lever_arms_m()`.
- Non-zero `VALID_MEASURED` with omitted frame resolves to `CoordinateFrame.OBJECT_ORIGIN`.
- Explicit `CoordinateFrame.UNKNOWN` and explicit `CoordinateFrame.OBJECT_ORIGIN` (even at `[0.0, 0.0, 0.0]`) are preserved.
- `MISSING` and `INVALID` geometry with omitted frame resolve to `CoordinateFrame.UNKNOWN`.
