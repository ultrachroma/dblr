# Notice and credits

This repository contains only code written by the DBLR authors (and agents working at their request). Nothing downloaded from others is included: no models, weights, model code, libraries, colour-profile data or third-party images. The one exception is `v03/motion_cmp/run_miscfilter.py`, a port of part of MISCFilter's code; see "Derived code" below.

DBLR's own code is free for noncommercial use under the PolyForm Noncommercial License 1.0.0 (see `LICENSE.md`). Anyone passing the code on must keep the `Required Notice:` line in that file.

## Works DBLR uses at run time (obtained separately by the user)

Licences below were read from the official sources on 2026-11-17 by the DBLR authors. Licences of third-party works are the responsibility of the user who downloads them; check them yourself. Links, versions and hashes are in `READ_ME_USE_YOUR_AGENT_TO_SET_UP.md`.

| Work | Credit | Licence as read on 2026-11-17 |
|---|---|---|
| MLWNet code | thqiu0419 and co-authors, https://github.com/thqiu0419/MLWNet | MIT (Copyright 2022 megvii-model) plus Apache-2.0 for BasicSR portions, in the LICENSE file at the pinned commit. |
| MLWNet weights | same | Not stated in the code licence. Not verified. |
| MISCFilter code | Chengxu Liu, https://github.com/ChengxuLiu/MISCFilter | MIT (Copyright 2024 Chengxu Liu). |
| MISCFilter weights | same | Not stated in the code licence. Not verified. |
| insightface `buffalo_l` face detector | deepinsight, https://github.com/deepinsight/insightface | Library code MIT. Models: non-commercial research purposes only, per the project's README. The README also says the `buffalo_l` package requires contacting insightface for licensing (checked 2026-11-17). Only `det_10g.onnx` is used, for face detection, not recognition. |
| Face-parsing SegFormer ONNX | Jonathan Dinu, https://huggingface.co/jonathandinu/face-parsing | Model card: non-commercial research and educational purposes; no licence tag. Based on NVIDIA mit-b5 (NVIDIA Source Code License: research or evaluation only for non-NVIDIA parties) and CelebAMask-HQ (non-commercial research only). |
| Python libraries | PyTorch, PySide6 (Qt), rawpy (LibRaw), OpenCV, NumPy, SciPy, tifffile, onnxruntime, Pillow, others | Per PyPI on 2026-11-17 for the newest versions: PySide6 LGPL-3.0/GPL; rawpy MIT (bundles LibRaw, which has its own licence); numpy BSD-3 and others; scipy BSD; opencv-python-headless Apache-2.0; pillow MIT-CMU; tifffile BSD-3; onnxruntime-gpu MIT; torch BSD-style and others. Pinned versions may differ. |
| Adobe Standard camera profile (DCP) data | Adobe, from the user's own Adobe software | Adobe's terms. Embedded in exported DNGs. Not shipped here. The user must check that their Adobe licence allows sharing exported DNGs. |

## Derived code in this repository

`v03/motion_cmp/run_miscfilter.py` contains a pure-PyTorch re-implementation of the forward pass of the MISCFilter CUDA/cupy kernel for use on Windows. It is derived from the MISCFilter project's code, so MISCFilter's MIT licence applies to that derived part. Its notice and licence text, as read at the pinned commit `aca59a8884cdf91f894dd0e7ca9f2527e4c9fd74`, follow and must stay with copies of that file:

```
MIT License

Copyright (c) 2024 Chengxu Liu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

A text search of the other files on 2026-11-17 found no third-party copyright or licence headers. That is not a legal clearance. Credits for any third-party example images added later will be listed here.

Panasonic and LUMIX are trademarks of Panasonic. Adobe is a trademark of Adobe. DBLR is not affiliated with or endorsed by them or by the authors of the works above.
