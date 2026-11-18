# DBLR v00.01.01b: setup instructions for your AI agent

**This file is written for an AI agent (Claude Code, Codex, or similar) that the user has pointed at this repository.**
Agent: read the whole file before doing anything. Then follow "Step 0" first. Do not skip it.

`<DBLR_ROOT>` below means the folder that contains this file (the repository root). All paths are relative to it.

---

## Step 0: tell the user this, in plain words, before anything else

Say this to the user (adapt the wording, keep the meaning):

> **DBLR is a work in progress (v00.01.01b, pre-release).** Structure, features, file layout, settings and outputs may change without notice. It is provided as-is, with no warranty. Work only on copies of your RAW files. It has only been tested on the author's own computer (Windows 11, NVIDIA RTX 3090), so it may not work on yours.
>
> **Not tested on a clean machine.** This package was tested only on the authors' computer, using a copy of the authors' own install. Setup may fail or need adjusting on yours. A coding agent or you may need to fix problems, so read the error, adjust, and tell the user what you changed. See "Not tested on a clean machine" below.
>
> This repository contains only the DBLR application code. Everything else DBLR needs comes from other people and is NOT included here: the AI models and their weight files, the model source code, the Python libraries, and (for DNG export) Adobe colour-profile data from your own Adobe software. Each of these has its own licence or terms. I will download them from their original sources, onto your machine only, and only after you say yes to each item. I will not accept any licence for you. You are responsible for reading the licences and for deciding whether they allow your use (personal, research or commercial). The DBLR authors read the main ones on 2026-11-17 (see NOTICE.md); that is not legal advice. For several items the licence is non-commercial (the face models) or unknown (the MLWNet and MISCFilter weights), and I will flag those and ask you separately.

Then wait for the user to acknowledge. If the user does not agree, stop and change nothing.

## Rules for you, the agent (binding)

1. Never accept a licence or terms on the user's behalf. Show the licence link, summarise what you can verify, and ask.
2. Never download, clone, install or copy anything the user has not approved. Ask item by item, or in the small groups shown in Step 2. Wait for the answer. Skip whatever is declined and say exactly what stops working (column "If declined").
3. Use only the sources listed in this file. If a link is dead, rate-limited or the file does not match the listed size and SHA-256: tell the user, STOP on that item, and do not substitute any other source, mirror or file.
4. Never open, modify, move, rename or upload the user's RAW files or photos. This setup does not need them.
5. Do not change application source code. Do not commit, push or create a remote. Do not edit files in this repository other than creating the folders and files listed below (they are git-ignored).
6. Do not weaken security: no disabling antivirus, no `--no-verify`, no running downloaded scripts that are not listed here.
7. Ask before deviating from any pinned version. If something differs on the user's machine, report it and let the user decide.
8. Never put passwords, tokens or personal data into commands or reports.

---

## Step 1: check the machine (read-only)

Report the result of each check to the user.

| Check | How | Needed |
|---|---|---|
| Windows 10/11 64-bit | `[Environment]::OSVersion` | Required (launchers are `.cmd`) |
| NVIDIA GPU, driver | `nvidia-smi` | Required. The app has no CPU fallback for processing. The authors used an RTX 3090 (24 GB); free VRAM is needed. The PyTorch build used (`cu130`) needs a driver that supports CUDA 13.0; NVIDIA's CUDA release notes give the minimum driver version (not verified by the DBLR authors). If the driver is older, tell the user. |
| Python 3.13 (64-bit) | `py -3.13 --version` or `python --version` | Authors used 3.13.11. Download: https://www.python.org/downloads/ (user's choice and approval) |
| Git | `git --version` | Required for cloning the model code |
| Free disk | about 1 GB for weights + about 4.5 GB for the Python environment (measured in a test install: weights about 0.9 GB, packages about 4.1 GB); the downloaded zips (the MISCFilter `checkpoints.zip` and the insightface `buffalo_l.zip`) need roughly another 0.5 GB until you delete them; keep several GB spare | Check |

Pinned versions below come from the authors' working install (package metadata of their environment). If the machine differs, tell the user and ask.

## Step 2: items, licences and approvals

Ask the user for each GROUP below. For every group show: what it is, credit, licence link, "licence not verified by the DBLR authors" where it says so, size, and what stops working if declined.

### 2.1 Model source code (git clones at pinned commits)

| # | Item | Used for in DBLR | Credit | Clone URL and pinned commit | Licence | Destination | Req. |
|---|---|---|---|---|---|---|---|
| C1 | MLWNet code | Motion deblur model, stage 1 | thqiu0419 and co-authors | https://github.com/thqiu0419/MLWNet.git @ `523d164b21b88004962a770c11da9b59da996638` | MIT (Copyright 2022 megvii-model) plus the Apache-2.0 licence for the BasicSR portions, in one LICENSE file. Read by the DBLR authors on 2026-11-17 at the pinned commit: https://github.com/thqiu0419/MLWNet/blob/523d164b21b88004962a770c11da9b59da996638/LICENSE . User to confirm. | `v03/motion_cmp/repos/MLWNet` | REQUIRED |
| C2 | MISCFilter code | Motion deblur model, stage 2 | Chengxu Liu and co-authors | https://github.com/ChengxuLiu/MISCFilter.git @ `aca59a8884cdf91f894dd0e7ca9f2527e4c9fd74` | MIT (Copyright 2024 Chengxu Liu). Read by the DBLR authors on 2026-11-17 at the pinned commit: https://github.com/ChengxuLiu/MISCFilter/blob/aca59a8884cdf91f894dd0e7ca9f2527e4c9fd74/LICENSE . User to confirm. | `v03/motion_cmp/repos/MISCFilter` | REQUIRED |

How: `git clone <url> <destination>` then `git -C <destination> -c advice.detachedHead=false checkout <commit>`, then confirm `git -C <destination> rev-parse HEAD` equals the pinned commit exactly. If it does not, stop on that item.
Note: the DBLR file `v03/motion_cmp/run_miscfilter.py` (included here) already contains DBLR's own PyTorch replacement for MISCFilter's CUDA/cupy kernel. Do not patch the clone.
If declined: DBLR cannot process frames (no deblur models). The app still opens but "Process new frame" is unavailable.

### 2.2 Model weights (files)

Verify every file's byte size and SHA-256 after download (`Get-FileHash -Algorithm SHA256 <file>`). A mismatch means: delete the file, tell the user, stop on that item.

| # | Item | Used for | Credit | Download | Licence | Destination (exact file) | Bytes | SHA-256 | Req. |
|---|---|---|---|---|---|---|---|---|---|
| W1 | MLWNet width-64 RealBlur-J weights | Stage 1 deblur | MLWNet authors (thqiu0419) | Google Drive file id `1lv3MCJgZUWgITUFNvgY8nU9YlpgE050W` (from the MLWNet README). Link: https://drive.google.com/file/d/1lv3MCJgZUWgITUFNvgY8nU9YlpgE050W/view . Authors used `python -m gdown 1lv3MCJgZUWgITUFNvgY8nU9YlpgE050W` | Weights licence not stated or verified by the DBLR authors. Check the MLWNet repo README. | `v03/motion_cmp/weights/MLWNet/mlwnet_w64_A.pth` | 380690009 | `113ba87dab255b2ffdf9b8e5026d2d1b1c83d0a756f18c4d3db73ab52b34156c` | REQUIRED |
| W2 | MISCFilter RealBlur checkpoints (zip) | Contains stage 2 weights | MISCFilter authors (Chengxu Liu) | Google Drive FOLDER https://drive.google.com/drive/folders/1M-Sc_u97vTQskfO6VMzPghb8LnerP8Id , file `checkpoints.zip`. The authors recorded this folder route as never re-tested; the zip's member path is `checkpoints/RealBlur_J.pth`. | Weights licence not verified by the DBLR authors. | Download the zip to `v03/motion_cmp/weights/MISCFilter/_tmp_download/`, verify it, then extract only the member `checkpoints/RealBlur_J.pth` to the W3 destination (the member's folder prefix `checkpoints/` matches the destination folder) | zip: 178752276 | zip: `4972e758f2fbc0e9ea5007b1fb3170e5872efd4622c371526cca26ae967583ff` | REQUIRED (with W3) |
| W3 | MISCFilter `RealBlur_J.pth` (from W2) | Stage 2 deblur | as W2 | extracted from W2 | as W2 | `v03/motion_cmp/weights/MISCFilter/checkpoints/RealBlur_J.pth` | 68870256 | `6a17b8d26dfe467755c63d7b2aab7f3d0dc2b8125edc30d8c12a475f71256a51` | REQUIRED |

If W1 to W3 are declined: same as 2.1 (no frame processing). After W3 verifies, ask the user whether to delete `_tmp_download/` (the zip is no longer needed).

### 2.3 Face-mask models: ASK SEPARATELY, EXPLICIT YES REQUIRED

These are optional. Without them DBLR still works; the automatic face mask is simply not produced (the app reports "face models missing" and you paint masks by hand).

| # | Item | Used for | Credit | Download | Licence | Destination | Bytes | SHA-256 | Req. |
|---|---|---|---|---|---|---|---|---|---|
| F1 | insightface `buffalo_l`, file `det_10g.onnx` only | Face detection for the automatic face mask | insightface project (deepinsight) | Model pack: https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip (pack described in the project's model zoo: https://github.com/deepinsight/insightface/tree/master/model_zoo). The DBLR authors did not record the exact URL they used; this is the insightface project's own release location, and you must verify the extracted file's hash below. | **Non-commercial research use only.** Checked by the DBLR authors on 2026-11-17: the project's README says its models, downloaded by hand or automatically, are for non-commercial research purposes only; the library code is MIT. The README also says the `buffalo_l` package requires contacting insightface (recognition-oss-pack@insightface.ai) for licensing. DBLR uses only `det_10g.onnx`, for face detection, not recognition. User must explicitly agree. https://github.com/deepinsight/insightface | `v03/motion_cmp/weights/insightface/models/buffalo_l/det_10g.onnx` (extract only this file from the zip) | 16923827 | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` | OPTIONAL |
| F2 | Face-parsing SegFormer ONNX | Face skin mask | Jonathan Dinu (Hugging Face `jonathandinu/face-parsing`) | https://huggingface.co/jonathandinu/face-parsing , file `onnx/model.onnx`: https://huggingface.co/jonathandinu/face-parsing/resolve/main/onnx/model.onnx | **Non-commercial research and educational use only.** Checked by the DBLR authors on 2026-11-17: the model card says "non-commercial research and educational purposes" and carries no licence tag. It is a fine-tune of NVIDIA `mit-b5` (NVIDIA Source Code License: non-NVIDIA parties may use it only for research or evaluation) trained on CelebAMask-HQ (non-commercial research only). Ask the user to read the model card and those upstream terms. | `v03/motion_cmp/weights/face_parsing/model.onnx` | 340316611 | `6d4e67af60ff78184745ebf74cc15163c0adc27d45cdeba31e3a03d1096fb8c3` | OPTIONAL |

If F1 or F2 is declined: no automatic face mask (both are needed for it).
The app's own dependency checker has no download route for F1. For F2 it can fetch the file from Hugging Face; use only after the user approved F2.

### 2.4 Adobe Standard colour profile (DCP): ASK SEPARATELY, EXPLICIT YES REQUIRED

| # | Item | Used for | Source | Licence | Path the app reads | Req. |
|---|---|---|---|---|---|---|
| A1 | `Panasonic DC-S5 Adobe Standard.dcp` | DBLR embeds the Adobe Standard camera profile data into every DNG it exports | **Not downloaded.** It is installed by the user's own Adobe software (Camera Raw, Lightroom Classic or Photoshop) | Adobe's terms for that software and profile data; https://www.adobe.com/legal/terms.html . Not verified by the DBLR authors. | `C:\ProgramData\Adobe\CameraRaw\CameraProfiles\Adobe Standard\Panasonic DC-S5 Adobe Standard.dcp` (fixed path in the app; it is not configurable) | OPTIONAL (needed for DNG export) |

What you do: check whether that file exists (read-only). Do NOT copy it anywhere, and never put it in this repository. Tell the user: exported DNGs will contain Adobe colour-profile data copied from their Adobe installation; they must confirm that their Adobe licence allows that, especially before sharing exported DNGs with others or using them commercially. This camera profile is for the Panasonic DC-S5 only; the app refuses a profile for another model.
If the file is missing or the user declines: DNG export fails with "DCP not found". Everything else (opening RAW, processing, editing, preview) still works. Do not obtain the file from anywhere else.

### 2.5 Python environment and libraries: ask as one group (with sub-notes)

Create the environment at EXACTLY `v03/motion_cmp/.venv_motion` (the launcher looks there):
`<python313> -m venv v03\motion_cmp\.venv_motion`, where `<python313>` is the Python 3.13 you found in Step 1 (`py -3.13` or the full path to its `python.exe`).

Pinned versions (from the authors' environment; `+cu130` means CUDA 13.0 builds):

| Package | Version | Used for | Where to read the licence (user to check) |
|---|---|---|---|
| torch, torchvision | 2.14.1+cu130, 0.29.1+cu130 | Model inference. Install from the PyTorch index https://download.pytorch.org/whl/cu130 | https://pytorch.org/ (BSD-style; check) |
| numpy | 2.5.4 | arrays | https://pypi.org/project/numpy/ |
| scipy | 1.18.1 | filters | https://pypi.org/project/scipy/ |
| opencv-python-headless | 5.0.0.93 | image ops (use the headless build, not `opencv-python`, so it does not clash with Qt) | https://pypi.org/project/opencv-python-headless/ |
| pillow | 13.0.0 | EXIF/image | https://pypi.org/project/pillow/ |
| tifffile | 2026.11.8 | TIFF/DNG writing | https://pypi.org/project/tifffile/ |
| **rawpy** | 0.28.0 | RAW decoding. **Wraps LibRaw**, which has its own licence (LGPL 2.1 / CDDL 1.0 per the LibRaw project). Explicit yes required. | https://pypi.org/project/rawpy/ , https://www.libraw.org/ |
| **PySide6** (+ shiboken6) | 6.12.0 | The app window (Qt for Python). Qt is LGPL/GPL/commercial; explicit yes required. | https://pypi.org/project/PySide6/ |
| onnxruntime-gpu | 1.31.1 | face models (only if F1/F2 approved) | https://pypi.org/project/onnxruntime-gpu/ |
| insightface | 2.1 | face detector wrapper (only if F1 approved). Its model terms are in F1. | https://pypi.org/project/insightface/ |
| onnx, onnxruntime | 1.23.2, 1.31.1 | as recorded in the authors' environment | |
| timm, einops, kornia, scikit-image, pywavelets, ptflops, yacs, addict, natsort, pyyaml, tqdm, lmdb, h5py, matplotlib, safetensors | timm 1.0.31, einops 0.8.2, kornia 0.9.0, scikit-image 0.26.0, pywavelets 1.10.0, ptflops 0.7.5, yacs 0.1.8, addict 2.4.0, natsort 8.4.0, pyyaml 6.0.3, tqdm 4.70.1, lmdb 3.0.0, h5py 3.16.0, matplotlib 3.11.2, safetensors 0.8.0 | model-code dependencies (MLWNet/MISCFilter) | check each on https://pypi.org/ |
| gdown, huggingface_hub | 6.5.1, 2.4.0 | only for downloading W1 and F2 via the app's checker or by hand | https://pypi.org/project/gdown/ , https://pypi.org/project/huggingface-hub/ |
| pytest | 9.2.0 | only if the user wants to run the tests | https://pypi.org/project/pytest/ |

Licences as listed by PyPI on 2026-11-17 for the newest published versions (the pinned versions may differ; the user must check): PySide6 LGPL-3.0, GPL-2.0 or GPL-3.0; rawpy MIT (bundles LibRaw, see its own licence); numpy BSD-3-Clause and others; scipy BSD; opencv-python-headless Apache-2.0; pillow MIT-CMU; tifffile BSD-3-Clause; onnxruntime-gpu MIT; gdown MIT; huggingface_hub Apache-2.0; pytest MIT; torch BSD-style and others; the `insightface` Python package states no licence on PyPI (its repository says the code is MIT and its models are non-commercial research only).

Install with `v03\motion_cmp\.venv_motion\Scripts\python.exe -m pip install ...` using `==` pins. Tell the user that pip downloads from pypi.org and that package licences vary. If a pinned version does not exist or does not install, STOP and ask the user (do not pick different versions silently).
If the user declines the environment (or rawpy or PySide6): DBLR cannot run at all.

---

## Step 3: execute (only approved items)

1. Step 0 acknowledged; Step 1 report given.
2. Create the folders under `<DBLR_ROOT>/v03/motion_cmp/` as needed (`repos`, `weights/...`). They are git-ignored.
3. Environment (2.5) -> clone code (2.1) -> download weights (2.2, then 2.3 if approved) -> check the DCP (2.4 if approved).
4. After every file: byte size and SHA-256 against the table. Show the user a short verified/failed list.
5. Run the dependency check from `<DBLR_ROOT>`: in PowerShell `.\DeBlur_v00.01.01b.cmd --check`, in cmd.exe `DeBlur_v00.01.01b.cmd --check`. It prints `OK 00.01.01b <path>` when the app imports; it does not check the weights. Then check the weights with the app's own checker:
   `v03\motion_cmp\.venv_motion\Scripts\python.exe -c "import sys; sys.path.insert(0,'app_v00.01.01b'); import _bootstrap; _bootstrap.register_app_package(); from app.wp_deps.manager import create_manager; import os; m=create_manager(repo_root=os.getcwd()); [print(s.item.key, s.state.name) for s in m.check(full_hash=True)]"`
   Expected `VERIFIED` (files) or `OK` (repos, python env) for approved items; `MISSING` or `NOT_DOWNLOADABLE` for declined or manual ones (`insightface_buffalo_l_det` always reports NOT_DOWNLOADABLE because the app has no route for it; that is normal if you placed the file by hand and `OK`/`VERIFIED` if present).
6. **Required: make `v01` importable (known issue KI-1).** One file (`v04/v4lib.py`) imports `deblur` through a hard-coded folder from the authors' own computer. Unless this computer has that folder, DBLR cannot process a frame. Ask the user to approve adding one small file inside DBLR's own Python environment (it changes no Windows or user setting): create `v03\motion_cmp\.venv_motion\Lib\site-packages\dblr_v01.pth` containing exactly one line, the absolute path of `<DBLR_ROOT>\v01` (plain text, no quotes). This file is git-ignored.
   Verify, in `<DBLR_ROOT>`, with the DBLR environment's Python (no terminal restart needed):
   `v03\motion_cmp\.venv_motion\Scripts\python.exe -c "import sys; sys.path.insert(0, r'<DBLR_ROOT>\v04'); import v4lib; print('ok')"`
   Expected output: `ok`. A `ModuleNotFoundError: No module named 'deblur'` means the `.pth` file is missing, misplaced or has the wrong path. If the user declines, say that DBLR will not process frames on this computer. This was tested only on the authors' computer, where the original folder exists; tell the user the result. (Fallback only if the `.pth` route fails and the user approves: set the user environment variable `PYTHONPATH` to the same folder; it affects every Python on the account.)
7. Optional, only if the user wants it: run the tests (the default run uses synthetic data): from `<DBLR_ROOT>`, with a fresh empty temp folder for each of `DEBLUR_FRAME_ROOT` and `DEBLUR_APP_DIR`, `CUDA_VISIBLE_DEVICES=-1`, `QT_QPA_PLATFORM=offscreen`:
   `v03\motion_cmp\.venv_motion\Scripts\python.exe -m pytest -c app_v00.01.01b/pytest.ini app_v00.01.01b/tests -q`
   Real-data tests need RAW files you do not have and skip themselves. Unset those variables afterwards; do not leave any `DEBLUR_*` variable set for normal use.
8. Report to the user: INSTALLED (item, version/hash verified), SKIPPED (declined, and what does not work), MISSING/FAILED (and why). Keep it short.

## How to launch DBLR (normal use)

Double-click `DeBlur_v00.01.01b.cmd` in `<DBLR_ROOT>`, or run it from a terminal. Do not set any `DEBLUR_*` environment variable for normal use. Then: File > Open RAW. A frame processes automatically (needs free GPU VRAM). Work on copies of your RAW files, never the only original. Settings go to `%LOCALAPPDATA%\DeBlur` and per-frame caches are written next to the RAW.

## Not tested on a clean machine

This setup was **not tested on a clean computer**. It was tested only on the authors' computer, with the model files and libraries copied from the authors' own install and checked by SHA-256. The following were never exercised: pip installing the pinned packages from the real indexes, downloading the weights and models from the real sources, running a frame on a GPU from this package, and running without the authors' original folder present. Expect that something may break: a pin may not install, a link may have moved, a path may be wrong, or a step may be missing. Known: KI-1 in `KNOWN_ISSUES.md` (step 6 above).

If a step fails, a coding agent or the installing user may need to fix it. Do it openly: tell the user what failed, what you changed and why, and do not hide a failure to finish. Do not weaken the approval, licence or SHA-256 rules to make a step pass. Never edit files in `app_v00.01.01b` unless the user approves. Tell the user to report what broke (documentation pull requests are welcome).

## Redownload button in the app

The app's dependency status can "Redownload" missing items. That runs on the user's machine and fetches the same third-party items from the sources above (Google Drive, Hugging Face, GitHub). It shows the user no licences or consent text, and it can fetch non-commercial items (including the face-parsing model F2). The same licence responsibility applies. As the setup agent, prefer the manual steps in this file and do not press it for the user.

## Credits and responsibility

DBLR code in this repository is by the DBLR authors; see `LICENSE.md` and `NOTICE.md`. Third-party works named above belong to their authors; DBLR redistributes none of them. The user is responsible for compliance with all third-party licences and terms.
