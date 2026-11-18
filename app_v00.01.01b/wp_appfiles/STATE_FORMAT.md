# DeBlur state file (.deblurstate), v00.01.01b, V0101B-W36

- Container: zip with exactly two members: `state.json` and `mask.npz`.
- `state.json`: `schema` = "deblur.state", `schema_version` = 1, `app_version`, `saved_utc`,
  `raw` {name, size, mtime, path}, `settings` (same JSON shape as `settings.json`).
- `mask.npz`: one array `mask`, float32, 2-D, finite, values 0..1, `allow_pickle=False`.
- Location: `<frame folder>\states\<stem>_<YYYYMMDD-HHMMSS>.deblurstate` (Save; never overwrites).
  Load-time backups: `states\_before_load_<stamp>_<n>.deblurstate` (exclusive, read-back verified).
- Validation before apply: zip members exact, schema/version, RAW identity present, mask dtype/shape/range,
  decompressed size capped at 4x the frame mask size.
- Not stored: model outputs, bokeh map, undo history.
- Schema change rule: bump `schema_version`; old readers must refuse unknown versions.
