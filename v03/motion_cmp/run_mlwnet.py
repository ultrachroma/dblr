"""MLWNet RealBlur-J width64 on motion_cmp inputs. Run with .venv_motion. usage: run_mlwnet.py"""
import os, sys, glob, time, numpy as np, cv2, torch, torch.nn.functional as F
R = r"N:\projects-cx-2026\ULTRACHROMA_2026_ComfyUI_dev\deblur_v03\motion_cmp"; sys.path.insert(0, R + r"\repos\MLWNet")
from basicsr.models.archs.MLWNet_arch import MLWNet_Local
out = R + os.sep + os.environ.get("MC_OUT", "outputs") + os.sep + r"mlwnet"; os.makedirs(out, exist_ok=True)
m = MLWNet_Local(dim=64, base_size=int(256 * 1.5)); sd = torch.load(R + r"\weights\MLWNet\mlwnet_w64_A.pth", map_location="cpu", weights_only=False)
sd = sd.get("params", sd.get("state_dict", sd)) if isinstance(sd, dict) else sd
print(m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)); m = m.cuda().eval()
for p in sorted(glob.glob(R + os.sep + os.environ.get("MC_IN", "inputs") + os.sep + "*_src" + os.environ.get("MC_SUF", "768") + ".png")):
    b = os.path.basename(p).replace("_src" + os.environ.get("MC_SUF", "768") + ".png", ""); img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(img.astype(np.float32) / 255).permute(2, 0, 1)[None].cuda(); h, w = x.shape[-2:]
    pad = lambda n: (n + 16) // 16 * 16 - n if n % 16 else 0
    xi = F.pad(x, (0, pad(w), 0, pad(h)), "reflect"); t = time.time()
    with torch.no_grad(): y = m(xi)[0][..., :h, :w]
    o = (y.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255 + .5).astype(np.uint8)
    cv2.imwrite(os.path.join(out, b + ".png"), cv2.cvtColor(o, cv2.COLOR_RGB2BGR)); print(b, "%.1fs" % (time.time() - t), "mean|diff|=%.2f" % np.abs(o.astype(float) - img).mean())
