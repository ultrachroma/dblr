# Known issues (v00.01.01b distribution)

This build is exactly the tested code (ver/v00.01.01b, commit cff82ae). Tested code is not modified for the distribution, so the issues below are disclosed, not fixed. The fix is planned for v00.01.02.

## KI-1: hard-coded workstation path strings (OPEN: disclosed, not fixed; fix planned for v00.01.02)

Eight code files contain a literal path to the authors' original workstation folder. Seven are inert or test-only. One is functional.

| File | Role |
|---|---|
| `v04/v4lib.py` (line 4) | **Functional.** Adds `<old folder>\v01` to the import path, then imports `deblur` from it. On a computer without that folder, the import fails unless `v01` is found some other way. See the workaround below. |
| `app_v00.01.01b/contracts/conventions.py` (91) | `REPO_ROOT_DEFAULT` fallback. Unused in normal runs: the launcher sets `DEBLUR_REPO_ROOT` to the clone. |
| `app_v00.01.01b/wp_worker/child.py` (160) | String token the worker replaces in the run scripts' source before running them. Not a link. |
| `v03/motion_cmp/run_mlwnet.py` (3), `run_miscfilter.py` (4) | Same token. |
| `app_v00.01.01b/fixtures/oracle_v04_gain.py` (18) | Test helper. |
| `app_v00.01.01b/tests/wp_ui/test_messages.py` (31), `tests/wp_worker/test_worker.py` (269) | Tests. |

Locate all with a text search for the old workstation folder name.

Workaround for the functional one (documentation only, not yet tested on a computer that lacks the old folder): make `<DBLR_ROOT>\v01` importable by adding a one-line `dblr_v01.pth` file (the absolute path of that folder) to the DBLR Python environment's site-packages, which changes no Windows or user setting. The nonexistent old path in `v4lib.py` is then skipped and `deblur` is found there. It is a required numbered step (step 6) in the setup file, done after the user approves the change, with a verify command that must print `ok`. The setup test (879 tests, launch check, offscreen launch) ran with the original folder present on the same machine, so it did not exercise this failure.

Planned fix (v00.01.02): derive paths from each file's own location, rename the run-script token consistently, update the tests. A candidate patch was prepared and passed the default suite, then was reverted to keep the build identical to the tested one.

## KI-2: internal references in the shipped code (disclosed, not fixed)

Code comments, labels and tests contain references to the authors' internal documents, work packages and folders that are not part of this package (for example `docs/DESIGN.md`, work-package labels, "MAIN checkout" and worktree wording in `run_deblur.cmd`, the photo ids `_S5_8882` and `_S5_8401` in tests). They are harmless. The code is kept identical to the tested build; this will be cleaned up in v00.01.02.

## KI-3: the app's Redownload button shows no licences

The button in the app's dependency status fetches third-party models, including non-commercial ones, without showing their licences. Use the setup file instead. Fix planned for v00.01.02: show the licence and ask for consent.

## Not verified in this release

- GPU inference on a frame, real pip installs from the package indexes, real downloads of weights and models (the setup test copied from a local install and verified SHA-256).
- Setup on a second, clean computer. The app has only been tested on the author's computer.
- Renaming or deleting the original workstation folder and re-running the checks.
- Licence terms of several third-party items (flagged in `READ_ME_USE_YOUR_AGENT_TO_SET_UP.md`). Verifying them is the user's responsibility.
- The insightface `buffalo_l.zip` URL is the insightface project's release location, not one the DBLR authors recorded.
