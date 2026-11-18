"""Small deterministic service fakes for UI tests."""
from __future__ import annotations

import time
import threading
from threading import Event

import numpy as np

from app.contracts.appfiles import Preferences
from app.contracts.deps import BadgeState, DepState, DepStatus, DependencyItem, Feature
from app.contracts.export import CameraIdentity, ExportResult, WhiteLevelInfo
from app.contracts.frames import FrameProbe, FrameStatus
from app.contracts.params import Rect
from app.contracts.region import RegionResult
from app.contracts.worker import Stage, VramStatus, WorkerEvent


class FakeGain:
    context_margin_px = 0
    def __init__(self): self.thread_ids=[]; self.frames=[]

    def gain_map(self, frame, mask, params):
        self.thread_ids.append(threading.get_ident()); self.frames.append(frame)
        return np.ones(mask.shape, np.float32)


class FakeRegion:
    def __init__(self): self.requests = []; self.thread_ids=[]; self.full_started=Event(); self.full_gate=None
    def thumbnail(self, view, max_long_side): return view
    def render_region(self, frame, mask, params, rect, cancel=None):
        self.thread_ids.append(threading.get_ident())
        self.requests.append((rect, params, time.perf_counter()))
        h, w = rect.h, rect.w
        before = np.asarray(frame.view[rect.y:rect.y+h, rect.x:rect.x+w], np.float32)
        yy,xx=np.mgrid[0:h,0:w]; gradient=((xx/max(1,w-1))+(yy/max(1,h-1)))*.05
        return RegionResult(rect, before, np.clip(before + gradient[:,:,None], 0, 1), np.ones((h,w),np.float32), 0.001)
    def render_full(self, frame, mask, params, progress=None, cancel=None):
        self.full_started.set()
        if self.full_gate is not None:self.full_gate.wait(3)
        rect = Rect(0,0,frame.view.shape[1],frame.view.shape[0])
        before = np.asarray(frame.view, np.float32)
        if progress: progress(type('P',(),{'stage':'render','fraction':1.0,'elapsed_s':.01,'message':''})())
        return RegionResult(rect,before,np.clip(before+.1,0,1),np.ones(before.shape[:2],np.float32),.01)


class FakeMask:
    def __init__(self): self.default_mask=np.zeros((600,400),np.float32); self.mask=self.default_mask.copy(); self.patches=[]; self.patch_calls=[]; self.stroke_patch=None
    def reset(self, default_mask, current=None): self.default_mask=default_mask.copy(); self.mask=(current if current is not None else default_mask).copy()
    def stroke_rect(self, stroke): return Rect(0,0,1,1)
    def apply_stroke(self, stroke): self.patches.append(stroke); return self.stroke_patch
    def apply_patch(self, patch, direction): self.patch_calls.append(direction); return patch.rect
    @staticmethod
    def build_default(auto_mask, shape): return np.zeros(shape,np.float32)


class FakeHistory:
    def __init__(self): self.calls=[]; self.undo_patch=None; self.redo_patch=None
    def push(self, patch): self.calls.append(('push',patch))
    def undo(self): self.calls.append(('undo',)); return self.undo_patch
    def redo(self): self.calls.append(('redo',)); return self.redo_patch
    def can_undo(self): return True
    def can_redo(self): return True
    def clear(self): self.calls.append(('clear',))
    @property
    def total_bytes(self): return 0
    @property
    def counts(self): return (0,0)


class FakeFrames:
    def __init__(self, status=FrameStatus.NEW): self.status=status; self.frame_dir='C:/frames/demo_deblur'; self.saved=[]; self.cleared=0; self.commits=[]; self.frame_dirs={}; self.arrays_by_dir={}; self.masks_by_dir={}; self.cleared_dirs=[]
    def frame_dir_for(self, raw_path): return self.frame_dirs.get(raw_path,self.frame_dir)
    def probe(self, raw_path): return FrameProbe(self.status,raw_path,self.frame_dir_for(raw_path))
    def begin_processing(self, raw_path): return self.frame_dir
    def commit_processing(self, frame_dir): self.commits.append(frame_dir); return FrameProbe(FrameStatus.COMPLETE,'raw',frame_dir)
    def discard_for_redo(self, frame_dir, keep_user_data): pass
    def load_arrays(self, frame_dir): return self.arrays_by_dir.get(frame_dir,FakeArrays())
    def load_mask(self, frame_dir): return self.masks_by_dir.get(frame_dir,np.zeros((600,400),np.float32)).copy()
    def save_mask(self, frame_dir, mask): self.saved.append(('mask',frame_dir,mask.copy()))
    def load_settings(self, frame_dir):
        from app.contracts.params import FrameSettings
        return FrameSettings()
    def save_settings(self, frame_dir, settings): self.saved.append(('settings',frame_dir))
    def load_ext_params(self, frame_dir):  # W21: inset area lives in settings_ext (W25 API)
        from app.contracts.params import V1_EXT_PARAMS
        return getattr(self, 'ext', {}).get(frame_dir, V1_EXT_PARAMS)
    def save_ext_params(self, frame_dir, ext): self.ext = {**getattr(self, 'ext', {}), frame_dir: ext}
    def clear_model_outputs(self, frame_dir): self.cleared_dirs.append(frame_dir); return 123
    def model_output_bytes(self, frame_dir): return 123


class FakeArrays:
    def __init__(self, shape=(600,400),view_value=0,auto_mask_value=0):
        self.view=np.full((*shape,3),view_value,np.float16); self.mlwnet=self.view; self.misc=self.view
        self.keep=np.ones(shape,np.float16); self.auto_mask=np.full(shape,auto_mask_value,np.float32); self.decode_info={}


class FakeAppFiles:
    def __init__(self): self.prefs=Preferences(); self.actions=[]; self.registered=[]
    def app_dir(self): return 'C:/appdata/DeBlur'
    def entries(self): return self.registered
    def upsert(self, entry): self.actions.append(('upsert',entry))
    def remove(self, raw_path): self.actions.append(('remove',raw_path))
    def scan(self): return []
    def total_registered_bytes(self): return 456
    def load_preferences(self): return self.prefs
    def save_preferences(self, prefs): self.prefs=prefs
    def reset_preferences(self): self.prefs=Preferences(); self.actions.append(('reset',)); return self.prefs
    def configure_logging(self, level='INFO'): return 'C:/appdata/DeBlur/deblur.log'


class FakeWorker:
    def __init__(self, events=None): self.events=events or []; self.handle=None
    def check_vram(self): return VramStatus('fake',100,100,None,True,False,'VRAM requirement not measured')
    def start(self, raw_path, frame_dir, on_event, face_models_available=True):
        self.last_callback=on_event; self.last_raw_path=raw_path; self.last_frame_dir=frame_dir
        self.handle=FakeJob(on_event,self.events)
        for scripted_event in self.events:self.handle.emit(scripted_event)
        return self.handle


class FakeJob:
    def __init__(self, callback, events): self.callback=callback; self.events=events; self.cancels=0; self.running=True
    def emit(self, event): self.callback(event)
    def cancel(self): self.cancels+=1; self.running=False
    def wait(self, timeout=None): return 0


class FakeDeps:
    def __init__(self, missing_process=False): self.missing_process=missing_process; self.redownload_calls=[]
    def items(self): return []
    def check(self, full_hash=False): return []
    def badge(self, statuses):
        if not self.missing_process: return BadgeState(False,[],frozenset(),0)
        item=DependencyItem('mlwnet','MLWNet','x',10,None,frozenset({Feature.PROCESS}),{'kind':'gdrive_file'})
        status=DepStatus(item,DepState.MISSING,None,'missing')
        return BadgeState(True,[status],frozenset({Feature.PROCESS}),10)
    def redownload(self, keys, progress=None, cancel=None): self.redownload_calls.append(list(keys)); return []


class FakeRaw:
    def validate_input(self, raw_path): pass
    def camera_identity(self, raw_path): return CameraIdentity('Panasonic','DC-S5',True,'')
    def white_level_info(self, raw_path): return WhiteLevelInfo(16383,16383,False,None)


class FakeExporter:
    def __init__(self): self.calls=[]
    def default_filename(self, raw_stem, params): return f'{raw_stem}_hybrid_v4_a{params.overall_amount:g}_f{params.face_amount:g}.dng'
    def export_dng(self, raw_path, gain_upright, out_path, overwrite=False, progress=None, cancel=None):
        self.calls.append((raw_path,out_path,overwrite)); return ExportResult(out_path,10,.01,16383,None,False,0,1.0)


def services(*, missing_process=False, worker_events=None):
    from app.contracts.services import AppServices
    return AppServices(FakeGain(),FakeRegion(),FakeMask(),FakeHistory(),FakeFrames(),FakeAppFiles(),FakeWorker(worker_events),FakeDeps(missing_process),FakeRaw(),FakeExporter())


def event(stage, elapsed=0.0, kind='progress'):
    return WorkerEvent(kind,stage,0.5,elapsed,stage.value if stage else '',{})
