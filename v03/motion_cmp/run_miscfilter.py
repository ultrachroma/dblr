"""MISCFilter (RealBlur-J/R, GoPro) with the cupy AdaCoF-style kernel ported to pure PyTorch (forward only, same math as kernel_Kernel_updateOutput).
usage: run_miscfilter.py [RealBlur_J|RealBlur_R|GoPro]. Run with .venv_motion."""
import os, sys, glob, time, types, numpy as np, cv2, torch, torch.nn as nn
R = r"N:\projects-cx-2026\ULTRACHROMA_2026_ComfyUI_dev\deblur_v03\motion_cmp"; sys.path.insert(0, R + r"\repos\MISCFilter")

def kernel_forward(inp, vertical, horizontal, offset_x, offset_y, weight):
    b, C, Hp, Wp = inp.shape; K = min(vertical.size(1), horizontal.size(1)); H = min(vertical.size(2), horizontal.size(2)); W = min(vertical.size(3), horizontal.size(3))
    assert Hp == H + K - 1 and Wp == W + K - 1
    ys = torch.arange(H, device=inp.device, dtype=torch.float32)[:, None].expand(H, W); xs = torch.arange(W, device=inp.device, dtype=torch.float32)[None, :].expand(H, W)
    flat = inp.reshape(b, C, Hp * Wp); out = inp.new_zeros(b, C, H, W); half = (K - 1) // 2
    def samp(yi, xi):  # yi,xi (b,H,W) int64
        idx = (yi * Wp + xi).reshape(b, 1, H * W).expand(b, C, H * W)
        return torch.gather(flat, 2, idx).reshape(b, C, H, W)
    for fy in range(K):
        for fx in range(K):
            d = fy * K + fx
            dx = offset_y[:, d]; dy = offset_x[:, d]                      # kernel: delta_x <- offset_y, delta_y <- offset_x
            vx = dx + xs + fx - half + 1; vy = dy + ys + fy - half + 1
            px = vx.clamp(0, Wp - 1); py = vy.clamp(0, Hp - 1)
            l0 = torch.floor(vx); t0 = torch.floor(vy)
            left = l0.clamp(0, Wp - 1); right = (l0 + 1).clamp(0, Wp - 1); top = t0.clamp(0, Hp - 1); bottom = (t0 + 1).clamp(0, Hp - 1)
            wl = (1 + (left - px)); wr = (1 - (right - px)); wt = (1 + (top - py)); wb = (1 - (bottom - py))
            li, ri, ti, bi = left.long(), right.long(), top.long(), bottom.long()
            val = (samp(ti, li) * (wl * wt)[:, None] + samp(ti, ri) * (wr * wt)[:, None] + samp(bi, li) * (wl * wb)[:, None] + samp(bi, ri) * (wr * wb)[:, None])
            out = out + val * (vertical[:, fy] * horizontal[:, fx] * weight[:, d])[:, None]
    return out

stub = types.ModuleType("models.MISCKernel_cuda"); stub.FunctionKernel = types.SimpleNamespace(apply=kernel_forward); sys.modules["models.MISCKernel_cuda"] = stub
from models.MISCFilterNet import MISCKernelNet
from models.layers import window_partitionx, window_reversex
WIN = int(os.environ.get("MC_WIN", "256")); tag = sys.argv[1] if len(sys.argv) > 1 else "RealBlur_J"; out = R + os.sep + os.environ.get("MC_OUT", "outputs") + os.sep + r"miscfilter_" + tag + ("" if WIN == 256 else "_win%d" % WIN); os.makedirs(out, exist_ok=True)
m = MISCKernelNet(inference=False); ck = torch.load(R + r"\weights\MISCFilter\checkpoints\%s.pth" % tag, map_location="cpu", weights_only=False)["state_dict"]
ck = {(k[7:] if k.startswith("module.") else k): v for k, v in ck.items()}; print(m.load_state_dict(ck, strict=True)); m = m.cuda().eval()
for p in sorted(glob.glob(R + os.sep + os.environ.get("MC_IN", "inputs") + os.sep + "*_src" + os.environ.get("MC_SUF", "768") + ".png")):
    b = os.path.basename(p).replace("_src" + os.environ.get("MC_SUF", "768") + ".png", ""); img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(img.astype(np.float32) / 255).permute(2, 0, 1)[None].cuda(); _, _, Hx, Wx = x.shape; t = time.time()
    with torch.no_grad():
        xr, bl = window_partitionx(x, WIN); y, _ = m(xr); y = window_reversex(y[0], WIN, Hx, Wx, bl)
    o = (y.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255 + .5).astype(np.uint8)
    cv2.imwrite(os.path.join(out, b + ".png"), cv2.cvtColor(o, cv2.COLOR_RGB2BGR)); print(b, "%.1fs" % (time.time() - t), "mean|diff|=%.2f" % np.abs(o.astype(float) - img).mean(), flush=True)
