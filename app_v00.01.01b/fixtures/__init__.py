"""Shared test fixtures (planner-owned, READ-ONLY for WPs).
- synthetic.py: deterministic generators; write into pytest tmp_path only.
- oracle_v04_gain.py: reference gain math extracted from v04/dng_v4.py (test oracle, not app code).
- real_fixtures_manifest.json: read-only real data for _S5_8882 (portrait) and _S5_8401 (landscape, extended ISO).
Never copy RAWs, weights or v04 intermediates into the repo or a worktree.
"""
