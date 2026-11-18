# Disclaimer: work in progress

DBLR v00.01.01b is a work in progress. It is a pre-release ("pre-beta").

- Structure, features, file layout, settings and outputs may change without notice.
- It is provided as-is, with no warranty of any kind.
- Work only on copies of your RAW files. Never point it at your only copy.
- It is built to work on other people's computers, but it has only been tested on the author's computer: Windows 11 Pro with an NVIDIA RTX 3090. It has not been tested on a clean machine, so setup may fail on yours and may need fixing by you or a coding agent.
- It needs an NVIDIA GPU and a Windows PC. Setup is done by your own AI agent, which needs its own account and settings.
- Third-party licences are your responsibility to verify. The models, weights, model code, libraries and colour-profile data DBLR uses belong to other people and carry their own licences, several of them non-commercial. The DBLR authors read the main ones on 2026-11-17 (results in `NOTICE.md`), but that is not legal advice, and the model weights of MLWNet and MISCFilter were not verified. Read them yourself and decide whether your use is allowed.
- "Free for noncommercial use" means exactly that. Paid or client work counts as commercial use. The face models are for non-commercial research only.
- This repository contains none of those third-party items. The setup file tells your own AI agent to fetch them from their original sources, only after you say yes to each one. Be aware: the app also has a "Redownload" button that fetches some of them when you click it, without showing their licences. Use the setup file instead.
- DBLR does face detection only (it finds faces to build a mask). It does no face recognition. It runs on your computer.
- Panasonic and LUMIX are trademarks of Panasonic. Adobe is a trademark of Adobe. DBLR is not affiliated with or endorsed by them or by the authors of the models it uses.
- Pull requests that improve the documentation are welcome. Report problems by opening an issue on the project's repository page.
- Known issues are listed in `KNOWN_ISSUES.md`. Credits are in `NOTICE.md`.
