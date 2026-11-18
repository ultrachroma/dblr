"""Model pipeline child. Outputs are staged in frame_dir and atomically renamed."""
import argparse, json, os, sys, time, subprocess, threading
from pathlib import Path
import numpy as np


PROTO_PREFIX = "@@DEBLUR1 "  # W49: only lines with this prefix are protocol messages; the parent (worker.py) ignores everything else
_PROTO = None


def claim_protocol_channel():
    """W49: library output (e.g. 'Skip loading CUDA and cuDNN DLLs since torch is imported.') must never reach the message channel.
    Keep a private dup of the original stdout for protocol messages, then point fd 1 and sys.stdout at stderr."""
    global _PROTO
    if _PROTO is not None: return
    try:
        sys.stdout.flush(); _PROTO = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n"); os.dup2(2, 1)
        sys.stdout = sys.stderr
    except (OSError, ValueError):
        _PROTO = None


def emit_message(obj):
    out = _PROTO if _PROTO is not None else sys.stdout
    out.write(PROTO_PREFIX + json.dumps(obj) + "\n"); out.flush()


CURRENT_STAGE = "decode"
STARTED = time.monotonic()


def _loader_argv(script_name, current_argv):
    if Path(script_name).name == "run_miscfilter.py":
        return ["worker", "RealBlur_J"]
    return current_argv


def _v04_model_input(view):
    return np.asarray(view, dtype=np.float16).astype(np.float32)


def _run_ordered_models(load_model, run_model, emit_progress, model_input):
    outputs = {}
    for stage in ("mlwnet", "misc"):
        emit_progress(stage, 0, f"Loading {stage}")
        outputs[stage] = run_model(stage, load_model(stage), model_input)
    return outputs


def _facejobs():
    """Import wp_worker.facejobs (needs the `app` package alias; the child runs as a plain script)."""
    here = Path(__file__).resolve().parents[1]
    if str(here) not in sys.path: sys.path.insert(0, str(here))
    import _bootstrap
    _bootstrap.register_app_package()
    from app.wp_worker import facejobs
    return facejobs


def _load_face_models(root, gpu):
    """insightface det_10g + SegFormer parser (v1 recipe). Jobs on the cache run on the CPU: no VRAM needed."""
    if not gpu: os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    mc = Path(root) / "v03" / "motion_cmp"
    sys.path.insert(0, str(mc)); from facemask import prob, binary, weight
    from insightface.app import FaceAnalysis
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
    fa = FaceAnalysis(name="buffalo_l", root=str(mc / "weights" / "insightface"), allowed_modules=["detection"], providers=providers)
    fa.prepare(ctx_id=0 if gpu else -1, det_size=(640, 640), det_thresh=.3)
    return _facejobs().Models(lambda img, scale: [(f.bbox.tolist(), float(f.det_score)) for f in fa.get(img)],
                              lambda window: prob(window, sizes=(768,), flip=False), binary, weight)


def _run_face_job(a, started):
    """Jobs 'faces' and 'add_face': cached misc.npy only, no torch, no GPU. Exit 3 + error 'cache_missing' if it is gone."""
    def msg(kind, stage=None, fraction=None, message="", payload=None):
        emit_message({"v":1,"kind":kind,"stage":stage,"fraction":fraction,
            "elapsed_s":time.monotonic()-started,"message":message,"payload":payload or {}})
    fj = _facejobs()
    try:
        if not (Path(a.frame_dir) / "misc.npy").is_file(): raise fj.CacheMissing("misc.npy is missing")
        models = _load_face_models(a.repo_root, gpu=False)
        if a.job == "faces":
            from app.contracts.params import FaceDetectParams
            params = FaceDetectParams(a.face_min_score, a.face_min_rel, a.face_max)
            result = fj.run_faces_job(a.frame_dir, params, a.replace.lower() == "true", models, msg)
        else:
            result = fj.run_add_face_job(a.frame_dir, a.x, a.y, models, msg)
    except fj.CacheMissing as exc:
        msg("error", "face_mask", None, f"cache_missing: {exc}", {"stage": "face_mask", "error": "cache_missing"})
        print(f"cache_missing: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(3)
    except Exception as exc:  # W45: report the real reason; a silent exit read as "did not finish"
        reason = f"{type(exc).__name__}: {exc}"
        msg("error", "face_mask", None, reason, {"stage": "face_mask", "error": "job_failed"})
        print(reason, file=sys.stderr, flush=True)
        raise SystemExit(4)
    msg("done", "ready", 1, "Faces complete", result)


def main(argv=None):
    global STARTED
    p = argparse.ArgumentParser()
    p.add_argument("--job", choices=("prep", "faces", "add_face"), default="prep")
    p.add_argument("--raw"); p.add_argument("--frame-dir", required=True)
    p.add_argument("--repo-root", required=True); p.add_argument("--python-decode")
    p.add_argument("--face-models", default="true")
    p.add_argument("--face-min-score", type=float, default=.30); p.add_argument("--face-min-rel", type=float, default=.10)
    p.add_argument("--face-max", type=int, default=8); p.add_argument("--replace", default="false")
    p.add_argument("--x", type=float, default=0.0); p.add_argument("--y", type=float, default=0.0)
    a = p.parse_args(argv)
    if a.job != "prep":
        STARTED = time.monotonic(); return _run_face_job(a, STARTED)
    if not a.raw or not a.python_decode: p.error("--raw and --python-decode are required for the prep job")
    root, out = Path(a.repo_root), Path(a.frame_dir)
    started, stage_times = time.monotonic(), {}
    STARTED = started
    def msg(kind, stage=None, fraction=None, message="", payload=None):
        global CURRENT_STAGE
        if stage and kind == "progress": CURRENT_STAGE = stage
        emit_message({"v":1,"kind":kind,"stage":stage,"fraction":fraction,
            "elapsed_s":time.monotonic()-started,"message":message,"payload":payload or {}})
    sys.path.insert(0, str(root / "v04"))
    import v4lib as L
    def atomic(name, writer):
        part = out / (name + ".part")
        try:
            with part.open("wb") as f: writer(f)
            os.replace(part, out / name)
        finally:
            part.unlink(missing_ok=True)
    def save_array(name, arr): atomic(name, lambda f: np.save(f, arr))
    def stage(name, fn):
        t = time.monotonic(); msg("progress", name, 0, f"Starting {name}")
        value = fn(); stage_times[name] = time.monotonic() - t
        msg("progress", name, 1, f"Finished {name}")
        return value
    M, raw_info = stage("decode", lambda: L.decode_v4(a.raw))
    ex = L.exposure(M); V, E = L.views(M, ex); keep, neg_frac = L.oog_keep(V)
    saved_view = E.astype(np.float16)
    save_array("view.npy", saved_view); save_array("keep.npy", keep.astype(np.float16))
    model_input = _v04_model_input(saved_view)

    import torch, torch.nn.functional as F, cv2
    # Reuse v04's model loaders/functions while keeping all output writes in frame_dir.
    peak_driver_bytes = [None]; monitor_stop = threading.Event()
    def sample_driver_vram():
        device = str(torch.cuda.current_device())
        while not monitor_stop.is_set():
            try:
                value = subprocess.check_output(["nvidia-smi", "--id="+device,
                    "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=5).strip().splitlines()[0]
                measured = int(value) * 1024**2
                peak_driver_bytes[0] = max(peak_driver_bytes[0] or 0, measured)
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                pass
            monitor_stop.wait(.5)
    monitor=threading.Thread(target=sample_driver_vram,daemon=True); monitor.start()
    MC = root / "v03" / "motion_cmp"
    old = r"N:\projects-cx-2026\ULTRACHROMA_2026_ComfyUI_dev\deblur_v03\motion_cmp"
    def load_model(fn):
        source = (MC / fn).read_text(encoding="utf-8").replace(old, str(MC)).split("for p in sorted")[0]
        source = source.replace("os.makedirs(out, exist_ok=True)", "pass")
        ns = {"__name__": "worker_" + fn}
        old_argv = sys.argv
        try:
            sys.argv = _loader_argv(fn, old_argv)
            exec(compile(source, str(MC / fn), "exec"), ns)
        finally:
            sys.argv = old_argv
        return ns
    tile_stats = {}
    def run_stage(name, model, img):
        H, W = img.shape[:2]; T, OV = 1280, 256
        ys = np.linspace(0, H-T, int(np.ceil((H-T)/(T-OV)))+1).round().astype(int)
        xs = np.linspace(0, W-T, int(np.ceil((W-T)/(T-OV)))+1).round().astype(int)
        def ramp(n, lo, hi):
            r=np.ones(n,np.float32); e=np.linspace(0,1,OV,dtype=np.float32); e=e*e*(3-2*e)
            if lo: r[:OV]=np.maximum(e,1e-3)
            if hi: r[-OV:]=np.minimum(r[-OV:],e[::-1]+1e-3)
            return r
        if name == "mlwnet":
            def predict(x): return model["m"](F.pad(x,(0,(16-x.shape[-1]%16)%16,0,(16-x.shape[-2]%16)%16),"reflect"))[0][...,:x.shape[-2],:x.shape[-1]]
        else:
            def predict(x):
                xr, bl = model["window_partitionx"](x, 1280)
                yy, _ = model["m"](xr)
                return model["window_reversex"](yy[0], 1280, x.shape[-2], x.shape[-1], bl)
        t=time.monotonic(); acc=np.zeros((H,W,3),np.float32); ws=np.zeros((H,W,1),np.float32); count=len(ys)*len(xs); tile_outputs={}
        for yi,y0 in enumerate(ys):
            for xi,x0 in enumerate(xs):
                x=torch.from_numpy(np.ascontiguousarray(img[y0:y0+T,x0:x0+T])).permute(2,0,1)[None].cuda()
                with torch.no_grad(): tile=predict(x).clamp(0,1)[0].permute(1,2,0).cpu().numpy()
                tile_outputs[(yi,xi)]=tile
                w=(ramp(T,yi>0,yi<len(ys)-1)[:,None]*ramp(T,xi>0,xi<len(xs)-1)[None,:])[...,None]
                acc[y0:y0+T,x0:x0+T]+=tile*w; ws[y0:y0+T,x0:x0+T]+=w
                msg("progress",name,(yi*len(xs)+xi+1)/count,f"{name} tile {yi*len(xs)+xi+1}/{count}")
        diffs=[]
        for yi in range(len(ys)):
            for xi in range(len(xs)-1):
                overlap=xs[xi]+T-xs[xi+1]
                diffs.append(np.abs(tile_outputs[(yi,xi)][:,T-overlap:]-tile_outputs[(yi,xi+1)][:,:overlap]).mean()*255)
        for yi in range(len(ys)-1):
            for xi in range(len(xs)):
                overlap=ys[yi]+T-ys[yi+1]
                diffs.append(np.abs(tile_outputs[(yi,xi)][T-overlap:]-tile_outputs[(yi+1,xi)][:overlap]).mean()*255)
        result=(acc/ws).astype(np.float16); save_array(name+".npy",result)
        stage_times[name]=time.monotonic()-t
        tile_stats[name]={"sec":stage_times[name],"tiles":len(tile_outputs),"overlap_diff_mean":float(np.mean(diffs)) if diffs else 0.0,"overlap_diff_max":float(np.max(diffs)) if diffs else 0.0}
        msg("progress",name,1,f"Finished {name}")
        return result
    model_outputs = _run_ordered_models(
        lambda name: load_model("run_mlwnet.py" if name == "mlwnet" else "run_miscfilter.py"),
        run_stage,
        lambda stage, fraction, message: msg("progress", stage, fraction, message),
        model_input)
    mi=model_outputs["misc"].astype(np.float32)
    face_status, face_box, face_window, face_count = "models_missing", None, None, 0
    mask = np.zeros(E.shape[:2], np.float32)
    face_started=time.monotonic(); msg("progress","face_mask",0,"Starting face mask")
    if a.face_models.lower() == "true":
        try:
            fj=_facejobs(); models=_load_face_models(root, gpu=True)
            bgr=cv2.cvtColor((mi*255+.5).astype(np.uint8),cv2.COLOR_RGB2BGR)
            r=fj.prep_faces(bgr, models, out)
            face_status, mask = r["status"], r["mask"]
            if face_status == "ok":
                f0=r["faces"][0]; face_box, face_window = f0["box"], f0["window"]; face_count=len(r["faces"])
            elif face_status == "models_missing":
                msg("log","face_mask",message=f"Face models unavailable: {r.get('error')}")
        except Exception as exc:
            msg("log","face_mask",message=f"Face models unavailable: {exc}")
            face_status="models_missing"
            mask.fill(0)
    save_array("auto_mask.npy",mask.astype(np.float32))
    msg("progress","face_mask",.9,"Computing bokeh map")
    try: _facejobs().prep_bokeh(out, saved_view)   # optional sidecar; failure never fails processing (lazy ensure_bokeh later)
    except Exception as exc: msg("log","face_mask",message=f"Bokeh map skipped: {exc}")
    stage_times["face_mask"]=time.monotonic()-face_started
    msg("progress","face_mask",1,"Finished face mask")
    monitor_stop.set(); monitor.join(timeout=5)
    info=dict(raw_info, schema="deblur.decode_info", schema_version=1, raw_path=str(Path(a.raw).resolve()),
        shape=list(E.shape[:2]), ex=ex, neg_frac=neg_frac, keep_mean=float(keep.mean()), make="", model="",
        face_mask_status=face_status, faces=face_count, face_box=face_box, face_window=face_window, stage_seconds=stage_times,
        peak_vram_bytes=int(torch.cuda.max_memory_allocated()), peak_vram_driver_bytes=peak_driver_bytes[0],
        tiles=tile_stats)
    atomic("decode_info.json",lambda f:f.write(json.dumps(info,indent=2).encode("utf-8")))
    msg("done","ready",1,"Processing complete",{"outputs":["view.npy","keep.npy","mlwnet.npy","misc.npy","auto_mask.npy","decode_info.json"],"stage_seconds":stage_times,"peak_vram_bytes":info["peak_vram_bytes"],"peak_vram_driver_bytes":peak_driver_bytes[0],"face_mask_status":face_status,"faces":face_count})


if __name__ == "__main__":
    claim_protocol_channel()  # W49: only as the real worker process; in-process callers (tests) keep their stdout
    try:
        main()
    except Exception as exc:
        emit_message({"v":1,"kind":"error","stage":CURRENT_STAGE,"fraction":None,
            "elapsed_s":time.monotonic()-STARTED,"message":str(exc),"payload":{"stage":CURRENT_STAGE}})
        print(str(exc), file=sys.stderr, flush=True)
        raise
