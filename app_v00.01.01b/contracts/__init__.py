"""Frozen shared contracts for DeBlur app v1 (planner-owned, READ-ONLY for every work package).

Every WP depends on other WPs ONLY through this package. Never import another WP's implementation.
A change request goes to docs/wp/CONTRACT_CHANGES.md; only the planner edits files here.

Modules
- conventions: constants, units, orientation, colour space, on-disk file names, env overrides.
- params:      GainParams, slider ranges, brush/viewport dataclasses, Rect.
- datatypes:   FrameArrays, Progress, CancelToken, callbacks.
- errors:      exception hierarchy.
- core:        GainLibrary protocol (WP-01).
- region:      RegionRenderer protocol (WP-02).
- mask:        MaskEngine protocol, MaskPatch (WP-03).
- history:     PatchHistory protocol (WP-04).
- frames:      FrameStore protocol, FrameStatus (WP-05).
- appfiles:    AppFiles protocol, CacheEntry, Preferences (WP-06).
- worker:      ModelWorker protocol, Stage, WorkerEvent, VramStatus, RuntimeConfig (WP-07).
- deps:        DependencyManager / Fetcher protocols, DependencyItem (WP-08).
- export:      RawInspector / Exporter protocols (WP-09).
- services:    AppServices bundle consumed by the UI (WP-10), built by integration (WP-11).
- schemas/*.json: JSON Schemas (draft 2020-12) for every on-disk JSON file.
- dependencies.json: dependency manifest data (sizes, SHA-256, sources) from docs/MODELS_AND_WEIGHTS.md.
"""
CONTRACT_VERSION = "1.0.6"  # W25 contract extension B (additive; see CONTRACT_CHANGES_v00.01.01b.md)
