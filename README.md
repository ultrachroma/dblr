# DBLR v00.01.01b

> **Work in progress (v00.01.01b, pre-release).** Structure, features, file layout, settings and outputs may change without notice. Provided as-is, no warranty. Work only on copies of your RAW files. Tested only on the author's computer (Windows 11, NVIDIA RTX 3090) and **not on a clean machine**, so setup may fail or need fixing by you or a coding agent. Third-party licences are your responsibility to verify. Paid or client work counts as commercial use, which the licence does not allow. Documentation pull requests are welcome. See `DISCLAIMER.md`.

DBLR is a Windows desktop app for deblurring Panasonic S5 RAW (RW2) frames and exporting the result as DNG.

## Set up (start here)

Point your AI agent (Claude Code, Codex or similar) at `READ_ME_USE_YOUR_AGENT_TO_SET_UP.md` in this folder and ask it to set DBLR up. It explains the licences, asks for your approval item by item, downloads what you approve, verifies it and checks the install.

**Bring your own models.** This repository contains only DBLR's own code. All models, weights, model code, libraries and colour-profile data come from third parties under their own terms, are fetched onto your machine by your agent (or by the app's Redownload button, which shows no licences), and you are responsible for checking their licences and suitability for your use.

## Launch

After setup, double-click `DeBlur_v00.01.01b.cmd`. Then File > Open RAW. Work on copies of your RAW files.

Setup includes one required step: the `v01` folder of this repository must be importable (known issue KI-1, see `KNOWN_ISSUES.md`). Your agent sets it up with your approval.

Free for noncommercial use under the PolyForm Noncommercial License 1.0.0 (source-available, not open source): see `LICENSE.md`. Credits and third-party notices: `NOTICE.md`.

Requirements in short: Windows 10 or 11, an NVIDIA GPU with a driver that supports CUDA 13.0, Python 3.13, Git, about 2 GB of free disk during model setup plus about 4.5 GB for the Python environment, and an AI agent (Claude Code, Codex or similar) to do the setup. Report problems by opening an issue on the project's repository page.
