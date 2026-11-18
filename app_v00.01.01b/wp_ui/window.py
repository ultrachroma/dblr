"""PySide6 UI shell. All pipeline work is injected through AppServices."""
from __future__ import annotations

import gc
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

from app.version import APP_TITLE, APP_VERSION
from PySide6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, Qt, QTimer, Signal, QThread
from PySide6.QtGui import QAction, QColor, QGuiApplication, QImage, QPainter, QPen, QKeySequence, QIntValidator
from PySide6.QtWidgets import (QApplication, QAbstractSpinBox, QCheckBox, QColorDialog, QComboBox, QDockWidget, QLineEdit, QPlainTextEdit, QTextEdit, QFileDialog, QFormLayout, QInputDialog,
    QFrame, QHBoxLayout, QLabel, QListWidget, QMainWindow, QMessageBox, QPushButton, QProgressBar, QScrollArea, QSizePolicy,
    QSlider, QDoubleSpinBox, QSplitter, QToolButton, QVBoxLayout, QWidget)

from app.contracts.deps import Feature
from app.contracts.errors import ContractViolation, FrameFolderError, OperationCancelled, VramInsufficientError, WorkerError
from app.contracts.frames import FrameStatus
from app.contracts.conventions import INSET_SIDE_MAX_PX, INSET_SIDE_MIN_PX, INSET_SIDE_PRESETS, INSET_SIZE_PX
from app.contracts.params import BrushMode, BrushSettings, FrameSettings, GainParams, Rect, SLIDER_RANGES, V1_EXT_PARAMS
from app.contracts.datatypes import Progress
from app.contracts.worker import STAGE_LABELS, Stage
from app.wp_integration.services import ensure_frame_bokeh
from app.wp_ui import messages as M
from app.wp_ui.deps_bar import DepsBanner
from app.wp_ui.tooltips import apply_tooltips  # V0101B-W10
from app.wp_ui.context_menus import install_context_menus  # V0101B-W32
from app.wp_history.param_history import DEBOUNCE_S, ParamHistory, labels as history_labels, load_history_file, write_history_file
from app.wp_ui.history_panel import HistoryPanel, SNAPSHOT_MARK
from app.wp_ui.tooltips import COMPARE_TIPS
from app.wp_ui.faces_panel import FacesPanel

HISTORY_FILE='param_history.json'  # W31 sidecar in the frame folder (optional; absent = empty history)
from app.wp_ui.messages import QueuedJobCancelled, status_text, user_message
from app.wp_ui.theme import TOKENS as T, apply_theme

_CACHE_CONFLICT_PREFIX = 'Frame folder belongs to'
class FacesBridge(QObject):
    """W34: worker thread -> GUI thread for face jobs (WorkerEvent objects)."""
    event=Signal(object)
def _ask_detect_mode(parent):
    """W34 Detect faces: 'keep' (default), 'replace' or None (Cancel). Keep is the default button; Esc = Cancel."""
    box=QMessageBox(parent); box.setWindowTitle(M.FACES_DETECT_TITLE); box.setText(M.FACES_DETECT_TEXT)
    keep=box.addButton(M.FACES_KEEP_TEXT,QMessageBox.ButtonRole.AcceptRole); replace=box.addButton(M.FACES_REPLACE_TEXT,QMessageBox.ButtonRole.DestructiveRole)
    cancel=box.addButton(M.FACES_CANCEL_TEXT,QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(keep); box.setEscapeButton(cancel); box.exec()
    clicked=box.clickedButton()
    return 'keep' if clicked is keep else 'replace' if clicked is replace else None
def _ask_reset(parent, title, text, ok_text):
    """W16B: confirm a reset. Cancel is the default and escape button; returns True only for the reset button."""
    box=QMessageBox(parent); box.setWindowTitle(title); box.setText(text)
    ok=box.addButton(ok_text,QMessageBox.ButtonRole.DestructiveRole); cancel=box.addButton(M.RESET_CANCEL_TEXT,QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel); box.setEscapeButton(cancel)
    box.exec()
    return box.clickedButton() is ok
def _ask_destructive(parent, title, text):
    """W43: confirm a destructive or irreversible action. No is the default and Escape button; Return never confirms by accident."""
    answer=QMessageBox.question(parent,title,text,QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
    return answer==QMessageBox.StandardButton.Yes
_COMPARE_HOLD_KEY=Qt.Key.Key_Backslash.value  # W37: hold to show the compare image over the whole inset
class CompareHoldFilter(QObject):
    """W37: application-level event filter for the hold-to-compare key. Auto-repeat is ignored; text fields never start a hold.
    The window clears the hold on deactivate and focus change."""
    def __init__(self,window):
        super().__init__(window); self._window=window
    def eventFilter(self,obj,event):
        if event.type() in (QEvent.Type.KeyPress,QEvent.Type.KeyRelease) and event.key()==_COMPARE_HOLD_KEY and not event.isAutoRepeat():
            if event.type()==QEvent.Type.KeyPress:
                if self._window._compare_hold_allowed(): self._window._set_compare_hold(True)
            else: self._window._set_compare_hold(False)
        return False
PREFS_SAVE_DELAY_MS = 400  # W16A: overlay preference changes are written this long after the last change, and on close
_QUIESCE_TIMEOUT_S = 2.0
RESIZE_REPAINT_DELAY_MS = 60  # W44
_CLEARABLE = (FrameStatus.COMPLETE, FrameStatus.CACHE_CLEARED, FrameStatus.INCOMPLETE)
_BUSY_TEXT = M.BUSY_TEXT
_EXPORT_TEXT = M.EXPORT_BUSY_TEXT
_PROCESSING_TEXT = M.PROCESSING_BUSY_TEXT
_NO_CACHE_TEXT = M.NO_CACHE_TEXT
_BOKEH_BUSY_TEXT = 'Computing bokeh map...'  # W30; W33 may move it to messages.py
_CLOSED_SUFFIX = M.CLOSED_SUFFIX
# Fade sliders: moved key -> (partner key, direction). start must stay below end, end above start.
_FADE_PAIRS = {'highlight_fade_start': ('highlight_fade_end', -1), 'highlight_fade_end': ('highlight_fade_start', 1),
               'shadow_fade_start': ('shadow_fade_end', -1), 'shadow_fade_end': ('shadow_fade_start', 1)}


class EventBridge(QObject):
    event = Signal(object)
    progress = Signal(object)


class CancelFlag:
    def __init__(self): self.cancelled=False
    def is_cancelled(self): return self.cancelled


class _RenderToken:
    """W38: cancel token of one inset render. Cancelled once a newer render was requested or the frame closed, so the renderer skips it before any work."""
    def __init__(self,window,generation): self._window=window; self._generation=generation
    def is_cancelled(self): return self._window._quiescing or self._window._render_generation!=self._generation


class FullRenderThread(QThread):
    completed = Signal(object)
    failed = Signal(object)
    progress = Signal(object)
    def __init__(self,services,frame,mask,params,flag,generation,frame_key,parent=None,bokeh_protect=0.0,frame_dir=None):
        super().__init__(parent); self.bokeh_protect=bokeh_protect; self.frame_dir=frame_dir; self.services=services; self.frame=frame; self.mask=mask; self.params=params; self.flag=flag; self.generation=generation; self.frame_key=frame_key
    def run(self):
        # The window parents this thread, so the finished object outlives preview_full(); drop the frame/mask here or every
        # earlier preview keeps the whole frame (and its open memmaps) alive after a frame switch.
        frame,mask=self.frame,self.mask; self.frame=None; self.mask=None
        try:
            kw={}
            if self.bokeh_protect>0:  # W30: wait for the bokeh map (old frames), never render with 0 instead
                self.progress.emit((self.generation,self.frame_key,Progress(stage='bokeh map',fraction=None,elapsed_s=0.0,message=_BOKEH_BUSY_TEXT)))
                ensure_frame_bokeh(self.services.frames,frame,self.frame_dir); kw={'bokeh_protect':self.bokeh_protect}
            self.completed.emit((self.generation,self.frame_key,self.services.region.render_full(frame,mask,self.params,lambda p:self.progress.emit((self.generation,self.frame_key,p)),self.flag,**kw)))
        except Exception as exc:self.failed.emit((self.generation,self.frame_key,exc))
        finally:frame=mask=None


from app.wp_ui.canvas import ImageCanvas, ZoomControl  # noqa: E402  (re-export)
from app.wp_ui.navigator import NavigatorWidget  # noqa: E402  (re-export)
from app.wp_ui.widgets import Pane, ResetOnDoubleClick, Section, _footer, _plain  # noqa: E402  (re-export)
from app.wp_ui.frame_info import FitHeight  # noqa: E402
from app.wp_ui.perf import LatencyLog  # noqa: E402  (W38)
from app.wp_ui.controls import AMOUNT_KEYS, BOKEH_KEY, DETAIL_KEYS, FADE_KEYS, DoubleClickReset, install_click_jump  # noqa: E402


def ask_cache_conflict(parent, text):
    """Note 36 dialog. Returns 'open' ("Open that folder") or 'cancel'. No clear choice: see MainWindow._show_cache_conflict."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle('Frame cache conflict')
    box.setText(text)
    open_btn = box.addButton('Open that folder', QMessageBox.ButtonRole.ActionRole)
    cancel_btn = box.addButton('Cancel', QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel_btn)
    box.exec()
    return 'open' if box.clickedButton() is open_btn else 'cancel'


def _is_local_abs_path(path):
    """True only for an absolute drive-letter or POSIX path. Rejects UNC, device (extended-length) and relative paths without touching the filesystem."""
    if not isinstance(path,str) or not path or chr(0) in path: return False
    norm=path.replace("/",chr(92))
    if norm.startswith(chr(92)*2): return False
    return os.path.isabs(path) and bool(os.path.splitdrive(path)[0] or path.startswith("/"))


class MainWindow(QMainWindow):
    def __init__(self, services, parent=None):
        super().__init__(parent); self.services=services; self.setWindowTitle(APP_TITLE); apply_theme(QApplication.instance()); self.setMinimumSize(1100,700); self.resize(1500,900)
        self.raw_path=None; self.frame=None; self.mask=None; self.image_shape=None
        self.inset_center=None; self._last_export_dir=None; self.params=GainParams(); self.ext_params=V1_EXT_PARAMS; self._bokeh_wait_for=None; self.brush=BrushSettings(); self.brush_mode=BrushMode.RESTORE
        self._ready=False; self._busy=False; self._started=0.; self.last_slider_latency_ms=None; self._slider_release=None
        self._render_generation=0; self._frame_key=None; self._job_generation=0; self._preview_generation=0; self._busy_owner=None; self._pending_paint_revision=None; self._pending_paint_generation=None; self._region_futures={}; self._service_futures={}; self._export_futures=[]; self._quiescing=False; self._region_executor=ThreadPoolExecutor(max_workers=2,thread_name_prefix='deblur-ui-work')
        self._bridge=EventBridge(self); self._bridge.event.connect(self.worker_event); self._bridge.progress.connect(self._render_progress)
        self._elapsed_timer=QTimer(self); self._elapsed_timer.setInterval(250); self._elapsed_timer.timeout.connect(self._tick_elapsed)
        self._render_timer=QTimer(self); self._render_timer.setSingleShot(True); self._render_timer.setInterval(20); self._render_timer.timeout.connect(self._render_inset)
        self._region_poll_timer=QTimer(self); self._region_poll_timer.setInterval(10); self._region_poll_timer.timeout.connect(self._poll_region_threads)
        self._history_file=None; self._history_last=None; self._param_history=ParamHistory()
        self._history_timer=QTimer(self); self._history_timer.setSingleShot(True); self._history_timer.setInterval(int(DEBOUNCE_S*1000)+100); self._history_timer.timeout.connect(self._history_flush)
        self._inset_error_text=None
        self._inset_pending=False  # W38: a request arrived while an inset render was in flight; runs when it finishes
        self._full_bokeh_src=None; self._full_bokeh=None  # W38: full-frame resample of the bokeh map, reused across inset renders
        self.latency=LatencyLog('slider release to inset paint')  # W38: measured intervals (ms), see wp_ui/perf.py
        self.preview_latency=LatencyLog('Preview full duration')
        self._build_views(); self._build_controls(); self._build_menu(); self._apply_preferences(); self._update_deps()
        self._set_busy(False)
        apply_tooltips(self)  # V0101B-W10: table-driven tooltips (wp_ui/tooltips.py)
        install_context_menus(self)  # V0101B-W32: right-click menus (wp_ui/context_menus.py)
        self._restore_window_geometry()  # W47/D5

    # ----- W47/D5: window geometry per monitor, in %LOCALAPPDATA%\DeBlur\window_geometry.json (preferences.json keys untouched)
    @staticmethod
    def _screen_key(screen):
        g=screen.geometry(); return f'{screen.name()}|{g.width()}x{g.height()}@{g.x()},{g.y()}'
    def _restore_window_geometry(self):
        af=self.services.appfiles; load=getattr(af,'load_window_geometry',None)
        if load is None: return
        try:
            data=load() or {}; screens=QGuiApplication.screens()
            if not screens: return
            by_key={self._screen_key(sc):sc for sc in screens}; entries=data.get('screens',{})
            key=data.get('last') if data.get('last') in by_key and data.get('last') in entries else None
            if key is None: return  # unknown monitor setup: default size and position
            e=entries[key]; avail=by_key[key].availableGeometry()
            w=max(self.minimumWidth(),min(int(e['w']),avail.width())); h=max(self.minimumHeight(),min(int(e['h']),avail.height()))
            rect=QRect(int(e['x']),int(e['y']),w,h); vis=rect.intersected(avail)
            if vis.width()<100 or vis.height()<100: rect.moveCenter(avail.center())  # off-screen: centre on that monitor
            self.setGeometry(rect)
            if e.get('maximized'): self.setWindowState(self.windowState()|Qt.WindowState.WindowMaximized)
        except Exception as exc: logging.getLogger('deblur').warning('window geometry not restored: %r',exc)
    def _save_window_geometry(self):
        af=self.services.appfiles; save=getattr(af,'save_window_geometry',None)
        if save is None or not self.isVisible(): return
        try:
            maxed=bool(self.windowState()&Qt.WindowState.WindowMaximized); g=self.normalGeometry() if maxed else self.geometry()
            sc=self.screen() or QGuiApplication.primaryScreen(); key=self._screen_key(sc)
            data=(getattr(af,'load_window_geometry')() or {}); screens=dict(data.get('screens',{}))
            screens[key]={'x':g.x(),'y':g.y(),'w':g.width(),'h':g.height(),'maximized':maxed}
            save({'last':key,'screens':screens})
        except Exception as exc: logging.getLogger('deblur').warning('window geometry not saved: %r',exc)

    def _build_views(self):
        self.navigator=NavigatorWidget(); self.navigator.point_changed.connect(self._navigator_moved)
        # W21 / note 6: "Inset area" control lives under the navigator (its white box shows the same area).
        self.inset_side_px=INSET_SIZE_PX
        self.inset_side_combo=QComboBox(); self.inset_side_combo.setEditable(True)
        self.inset_side_combo.addItems([str(p) for p in INSET_SIDE_PRESETS]); self.inset_side_combo.lineEdit().setValidator(QIntValidator(INSET_SIDE_MIN_PX,INSET_SIDE_MAX_PX))
        self.inset_side_combo.setCurrentText(str(self.inset_side_px)); self.inset_side_combo.setToolTip(f'Inset area: side of the inset source area in px ({INSET_SIDE_MIN_PX}..{INSET_SIDE_MAX_PX}, clamped to the image)')
        self.inset_side_combo.activated.connect(lambda _i:self._inset_side_from_combo()); self.inset_side_combo.lineEdit().editingFinished.connect(self._inset_side_from_combo)
        side_footer=_plain(QWidget()); side_row=QHBoxLayout(side_footer); side_row.setContentsMargins(8,4,8,4); side_row.setSpacing(8); side_row.addWidget(QLabel('Inset area')); side_row.addWidget(self.inset_side_combo,1)
        self.navigator_dock=Pane('Navigator',self.navigator,side_footer)
        self.inset_view=ImageCanvas(); self.inset_view.panned.connect(self._inset_panned)
        self.inset_view.stroke.connect(self._apply_brush_stroke)
        self.inset_view.painted.connect(self._inset_painted)
        self.inset_slider=QSlider(Qt.Orientation.Horizontal); self.inset_slider.setRange(0,100); self.inset_slider.setValue(50); self.inset_slider.valueChanged.connect(lambda x:self._set_split(self.inset_view,x))
        self.inset_view.divider_changed.connect(lambda v,final:self._set_split(self.inset_view,v*100,final,self.inset_slider))
        self.inset_zoom=ZoomControl(); self.inset_view.scale_changed.connect(self.inset_zoom.set_percent)
        self._build_compare_controls()
        self.inset_dock=Pane('Inset preview',self.inset_view,self._pane_footer(self._inset_footer(_footer(self.inset_slider)),self.inset_zoom))
        self.full_view=ImageCanvas(); self.full_view.panned.connect(self._full_panned); self.full_view.pan_locked_when_fits=True; self._full_stale=False
        self.full_slider=QSlider(Qt.Orientation.Horizontal); self.full_slider.setRange(0,100); self.full_slider.setValue(50); self.full_slider.valueChanged.connect(lambda x:self._set_split(self.full_view,x))
        self.full_view.divider_changed.connect(lambda v,final:self._set_split(self.full_view,v*100,final,self.full_slider))
        self.full_footer=_footer(self.full_slider); self.full_footer.setVisible(False)  # W07: no divider until an 'after' exists
        self.full_zoom=ZoomControl(); self.full_view.scale_changed.connect(self.full_zoom.set_percent)
        self.full_dock=Pane('Full frame',self.full_view,self._pane_footer(self.full_footer,self.full_zoom))
        self.inset_zoom.requested.connect(lambda pct:self._zoom_requested(self.inset_view,self.full_view,pct))
        self.full_zoom.requested.connect(lambda pct:self._zoom_requested(self.full_view,self.inset_view,pct))
        for p in (self.inset_dock,self.full_dock): p.setMinimumSize(240,200)
        self.viewport_docks={'navigator':self.navigator_dock,'inset':self.inset_dock,'full':self.full_dock}
        self.show_checks={}
        for n,d in self.viewport_docks.items():
            c=QCheckBox(n.title() if n!='full' else 'Full frame'); c.setToolTip('Show '+n); c.setChecked(True); c.toggled.connect(lambda shown,name=n:(self._toggle_view(name,shown),self._overlay_prefs_changed())); self.show_checks[n]=c
        self.link_pan_check=QCheckBox('Link pan/zoom'); self.link_pan_check.setChecked(True); self.link_pan_check.toggled.connect(lambda _:(self._save_settings(),self._overlay_prefs_changed()))

    def _slider_row(self,label,slider,default,fmt):
        row=_plain(QWidget()); l=QHBoxLayout(row); l.setContentsMargins(0,0,0,0); l.setSpacing(8)
        name=QLabel(label); name.setProperty('role','muted'); name.setFixedWidth(100); value=QLabel(); value.setProperty('role','value'); value.setFixedWidth(44); value.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)
        l.addWidget(name); l.addWidget(slider,1); l.addWidget(value)
        slider.valueChanged.connect(lambda _v,lab=value,f=fmt,sl=slider:lab.setText(f(sl.value()))); value.setText(fmt(slider.value()))
        install_click_jump(slider); DoubleClickReset(slider,slider,default); DoubleClickReset(name,slider,default)
        slider.setToolTip(label+' (click to jump, double-click to reset)'); name.setToolTip(label+' (double-click to reset)'); return row,value
    def _group(self,*rows,spacing=6):
        w=_plain(QWidget()); l=QVBoxLayout(w); l.setContentsMargins(0,0,0,0); l.setSpacing(spacing)
        for r in rows: l.addWidget(r) if isinstance(r,QWidget) else l.addLayout(r)
        return w

    def _build_controls(self):
        self.adjust_controls=[]; self.sliders={}; self.slider_values={}
        self.open_button=QPushButton('Open RAW'); self.open_button.clicked.connect(self.open_raw)
        defaults=GainParams()
        labels={'overall_amount':'Overall amount','face_amount':'Face amount','detail_sigma_px':'Detail scale','gain_cap':'Gain cap','highlight_fade_start':'Highlight start','highlight_fade_end':'Highlight end','shadow_fade_start':'Shadow start','shadow_fade_end':'Shadow end'}
        rows={}
        for key,(lo,hi,step) in SLIDER_RANGES.items():
            s=QSlider(Qt.Orientation.Horizontal); scale=1000; s.setRange(round(lo*scale),round(hi*scale)); s.setValue(round(getattr(self.params,key)*scale)); s.setSingleStep(max(1,round(step*scale)))
            s.valueChanged.connect(lambda v,k=key,sc=scale:self._slider_changed(k,v/sc)); s.sliderReleased.connect(self._slider_released)
            decimals=0 if step>=1 else (3 if step<.01 else 2)
            self.sliders[key]=s; self.adjust_controls.append(s); rows[key],self.slider_values[key]=self._slider_row(labels[key],s,round(getattr(defaults,key)*scale),lambda v,d=decimals:f'{v/1000:.{d}f}')
        from app.contracts.params import ExtParams  # W33: factory bokeh default (0.75) for the slider
        self.bokeh_slider=QSlider(Qt.Orientation.Horizontal); self.bokeh_slider.setRange(0,1000); self.bokeh_slider.setSingleStep(50); self.bokeh_slider.setValue(round(ExtParams().bokeh_protect*1000))
        self.bokeh_slider.valueChanged.connect(lambda v:self._apply_bokeh(v/1000,save=True)); self.bokeh_slider.sliderReleased.connect(self._slider_released); self.adjust_controls.append(self.bokeh_slider)
        self.bokeh_row,self.bokeh_value_label=self._slider_row('Protect bokeh',self.bokeh_slider,round(ExtParams().bokeh_protect*1000),lambda v:f'{v/1000:.2f}')
        self.bokeh_slider.setToolTip('Protect bokeh: 0.00 to 1.00, default 0.75 (click to jump, double-click to reset)')
        self.show_bokeh_check=QCheckBox('Show bokeh map'); self.show_bokeh_check.setToolTip('Red tint of the bokeh map on inset and full frame (view only; off by default)')
        self.show_bokeh_check.toggled.connect(self._show_bokeh_toggled); self.adjust_controls.append(self.show_bokeh_check)
        self.brush_edit=QCheckBox('Edit mask'); self.brush_edit.setToolTip('Enable brush editing.'); self.brush_edit.toggled.connect(self._paint_mode_changed)
        self.brush_mode_combo=QComboBox(); self.brush_mode_combo.addItems(['White','Black','Gray','Restore']); self.brush_mode_combo.currentTextChanged.connect(lambda x:setattr(self,'brush_mode',BrushMode(x.lower())))
        self.brush_size=QDoubleSpinBox(); self.brush_size.setRange(1,1000); self.brush_size.setValue(100)
        self.brush_feather=QDoubleSpinBox(); self.brush_feather.setRange(0,1000); self.brush_feather.setValue(48)
        self.brush_opacity=QDoubleSpinBox(); self.brush_opacity.setRange(0,1); self.brush_opacity.setSingleStep(.05); self.brush_opacity.setValue(1)
        self.gray_value=QDoubleSpinBox(); self.gray_value.setRange(0,1); self.gray_value.setSingleStep(.05); self.gray_value.setValue(.5)
        brush_form=QFormLayout(); brush_form.setContentsMargins(0,0,0,0); brush_form.setHorizontalSpacing(8); brush_form.setVerticalSpacing(4); brush_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        for label,widget in [('Mode',self.brush_mode_combo),('Size',self.brush_size),('Feather',self.brush_feather),('Opacity',self.brush_opacity),('Gray value',self.gray_value)]:
            cap=QLabel(label); cap.setProperty('role','muted'); brush_form.addRow(cap,widget); self.adjust_controls.append(widget)
        self.adjust_controls.append(self.brush_edit)
        self._prefs_dirty=False; self._loading_prefs=False
        self._prefs_timer=QTimer(self); self._prefs_timer.setSingleShot(True); self._prefs_timer.setInterval(PREFS_SAVE_DELAY_MS); self._prefs_timer.timeout.connect(self.flush_preferences)
        self.overlay_opacity=QSlider(Qt.Orientation.Horizontal); self.overlay_opacity.setRange(0,100); self.overlay_opacity.setValue(35); self.overlay_opacity.valueChanged.connect(lambda _:(self._update_overlay(),self._overlay_prefs_changed()))
        overlay_row,_v=self._slider_row('Overlay opacity',self.overlay_opacity,35,lambda v:f'{v}%')
        self.overlay_colour=QPushButton('Overlay colour'); self.overlay_colour.clicked.connect(self._choose_overlay_colour)
        self.overlay_hide=QCheckBox('Hide mask overlay'); self.overlay_hide.toggled.connect(lambda _:(self._update_overlay(),self._overlay_prefs_changed()))
        self.mask_view_check=QCheckBox(M.MASK_VIEW_TEXT); self.mask_view_check.toggled.connect(self._mask_view_changed)  # W28: session-only
        self.brush_size.valueChanged.connect(lambda _:self._sync_brush_ring()); self.brush_feather.valueChanged.connect(lambda _:self._sync_brush_ring()); self.brush_edit.toggled.connect(lambda _:self._sync_brush_ring())
        self._sync_brush_ring()
        self.reset_mask_button=QPushButton(M.RESET_MASK_BUTTON_TEXT); self.reset_mask_button.clicked.connect(self.reset_mask_tools)
        self.adjust_controls.extend((self.overlay_opacity,self.overlay_colour,self.overlay_hide,self.reset_mask_button))
        self.undo_button=QPushButton('Undo'); self.undo_button.clicked.connect(lambda:self.undo()); self.redo_button=QPushButton('Redo'); self.redo_button.clicked.connect(lambda:self.redo())
        hist=_plain(QWidget()); hl=QHBoxLayout(hist); hl.setContentsMargins(0,0,0,0); hl.setSpacing(6); hl.addWidget(self.undo_button); hl.addWidget(self.redo_button); self.adjust_controls.extend((self.undo_button,self.redo_button))
        self.process_button=QPushButton('Process new frame'); self.process_button.setProperty('primary',True); self.process_button.clicked.connect(self._process_or_redownload)
        self.preview_button=QPushButton('Preview full'); self.preview_button.clicked.connect(self.preview_full); self.adjust_controls.append(self.preview_button)
        self.export_button=QPushButton('Export'); self.export_button.setProperty('primary',True); self.export_button.clicked.connect(self.export_current); self.adjust_controls.append(self.export_button)
        self.cancel_button=QPushButton('Cancel'); self.cancel_button.clicked.connect(self.cancel_job); self.cancel_button.setEnabled(False)
        self.progress=QProgressBar(); self.progress.setFixedWidth(180); self.progress.setTextVisible(False); self.stage_label=QLabel('Ready'); self.elapsed_label=QLabel('00:00')
        # one chip: quiet "Dependencies OK" when all present, warning badge "Dependencies missing (n)" otherwise
        self.warning_badge=QPushButton(M.DEPS_OK_TEXT); self.warning_badge.setProperty('badge',False)
        self.warning_dialog=QListWidget(); self.dependency_list=self.warning_dialog; self.dependency_list.setMaximumHeight(120)
        self.warning_badge.clicked.connect(lambda:self.deps_banner.toggle_details())
        self.dependency_list.itemDoubleClicked.connect(lambda item:self.redownload_selected())
        redownload=QPushButton(M.DEPS_DOWNLOAD_SELECTED_TEXT); redownload.clicked.connect(self.redownload_selected)
        redownload_all=QPushButton(M.DEPS_DOWNLOAD_ALL_TEXT); redownload_all.clicked.connect(self.redownload_all)
        self.check_updates_button=QPushButton(M.DEPS_CHECK_TEXT); self.check_updates_button.clicked.connect(self._check_for_updates)
        self._deps_attempted=False
        self.camera_warning=QLabel(''); self.camera_warning.setProperty('role','warn'); self.camera_warning.setWordWrap(True)
        self.info_label=QLabel(''); self.info_label.setProperty('role','muted'); self.info_label.setWordWrap(True)
        self.frame_name=QLabel(M.FRAME_NONE_TEXT); self.frame_camera=QLabel(''); self.frame_state=QLabel(''); self.frame_cache=QLabel('')
        for lab in (self.frame_name,self.frame_camera,self.frame_state,self.frame_cache): lab.setProperty('role','value'); lab.setWordWrap(True)
        maintenance=[]
        for label,slot in [('Clear cache',self.clear_cache),('Clear all',self.clear_all),('Open processing data folder',self.open_processing_folder),(M.MENU_APP_DATA_TEXT,self.open_app_folder),(M.MENU_INSTALL_TEXT,self.open_install_folder)]:
            b=QPushButton(label); b.clicked.connect(slot); maintenance.append(b); setattr(self,label.lower().replace(' ','_')+'_button',b)
        self.open_app_folder_button=self.open_app_data_folder_button  # W16B-V: old attribute name kept (DESIGN rule 9)
        self.open_processing_data_folder_button.setVisible(False)
        for key in ('Ctrl+Z','Ctrl+Y'):
            act=QAction(self); act.setShortcut(QKeySequence(key)); self.addAction(act)
            if key.endswith('Z'): act.triggered.connect(self.undo)
            else: act.triggered.connect(self.redo)
            setattr(self,'undo_action' if key.endswith('Z') else 'redo_action',act)
        self._faces_build()
        self._assemble(rows,brush_form,overlay_row,hist,redownload,redownload_all,maintenance)

    def _assemble(self,rows,brush_form,overlay_row,hist,redownload,redownload_all,maintenance):
        # toolbar: primary actions left, view toggles right
        tb=self.addToolBar('Main'); tb.setObjectName('main_toolbar'); tb.setMovable(False); tb.setFloatable(False); self.toolbar=tb
        for w in (self.open_button,self.process_button,self.preview_button,self.export_button,self.cancel_button): tb.addWidget(w)
        spacer=_plain(QWidget()); spacer.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Preferred); tb.addWidget(spacer)
        # dependencies chip: quiet when all present, badge when something is missing
        tb.addWidget(self.warning_badge); tb.addWidget(self.check_updates_button)
        view=QLabel('VIEW'); view.setProperty('role','heading'); tb.addWidget(view)
        for c in self.show_checks.values(): tb.addWidget(c)
        tb.addSeparator(); tb.addWidget(self.link_pan_check)
        # status bar
        sb=self.statusBar(); sb.setSizeGripEnabled(False); sb.addWidget(self.stage_label); sb.addWidget(self.progress); sb.addWidget(self.elapsed_label)
        # left column, top to bottom: Frame, navigator, controls (notes 8, 20, 23). Dependencies live in the banner.
        frame_body=self._group(self.frame_name,self.frame_camera,self.frame_state,self.frame_cache,self.camera_warning,self.info_label,spacing=4)
        status_inner=_plain(QWidget()); sl=QVBoxLayout(status_inner); sl.setContentsMargins(0,0,0,0); sl.setSpacing(0)
        self.frame_section=Section('Frame',frame_body)
        sl.addWidget(self.frame_section); sl.addStretch(1)
        self.status_dock=QScrollArea(); self.status_dock.setWidgetResizable(True); self.status_dock.setFrameShape(QFrame.Shape.NoFrame); self.status_dock.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff); self.status_dock.setWidget(status_inner)
        left=QFrame(); left.setProperty('role','column'); ll=QVBoxLayout(left); ll.setContentsMargins(0,0,0,0); ll.setSpacing(4)
        self.navigator.setMinimumSize(160,140)
        FitHeight(self.status_dock); ll.addWidget(self.status_dock,0); ll.addWidget(self.navigator_dock,1)  # controls_scroll is added after it is built below
        left.setMinimumWidth(290); left.setMaximumWidth(440)
        # centre: inset + full frame, the dominant area
        centre=QSplitter(Qt.Orientation.Horizontal); centre.setChildrenCollapsible(False); centre.setHandleWidth(4); centre.addWidget(self.inset_dock); centre.addWidget(self.full_dock); centre.setStretchFactor(0,1); centre.setStretchFactor(1,1); centre.setSizes([500,500])
        self.centre_splitter=centre
        # right column: collapsible sections
        inner=_plain(QWidget()); il=QVBoxLayout(inner); il.setContentsMargins(0,0,0,0); il.setSpacing(0)
        self.sections={}
        def add(title,widget,expanded=True): sec=Section(title,widget,expanded); self.sections[title]=sec; il.addWidget(sec)
        def caption(text): c=QLabel(text); c.setProperty('role','muted'); c.setWordWrap(True); return c
        def reset_btn(text,keys,attr): b=QPushButton(text); b.clicked.connect(lambda _=False,k=keys:self._reset_keys(k)); setattr(self,attr,b); self.adjust_controls.append(b); return b
        def default_row(keys,tag):
            """Note 19 / S7: save section to my default; reset section to my default. Open frame changes only on the reset."""
            row=QHBoxLayout(); row.setContentsMargins(0,0,0,0); row.setSpacing(6)
            save=QPushButton('Save as my default'); save.clicked.connect(lambda _=False,k=keys:self._save_default_keys(k))
            back=QPushButton('Reset to my default'); back.clicked.connect(lambda _=False,k=keys:self._reset_to_default_keys(k))
            setattr(self,f'save_{tag}_default_button',save); setattr(self,f'reset_{tag}_to_default_button',back)
            self.adjust_controls.extend((save,back)); row.addWidget(save); row.addWidget(back); return row
        add('Amount',self._group(rows['overall_amount'],rows['face_amount'],caption('Overall: whole frame. Face: where the mask is white'),self.bokeh_row,caption('Applies to: out-of-focus areas outside the face mask'),self.show_bokeh_check,reset_btn('Reset amounts',AMOUNT_KEYS,'reset_amounts_button'),default_row(AMOUNT_KEYS,'amounts'),spacing=4))
        add('Detail',self._group(rows['detail_sigma_px'],rows['gain_cap'],caption('Applies to: whole frame'),reset_btn('Reset detail',DETAIL_KEYS,'reset_detail_button'),default_row(DETAIL_KEYS,'detail'),spacing=4))
        add('Fades',self._group(rows['highlight_fade_start'],rows['highlight_fade_end'],rows['shadow_fade_start'],rows['shadow_fade_end'],caption('Applies to: whole frame'),reset_btn('Reset fades',FADE_KEYS,'reset_fades_button'),default_row(FADE_KEYS,'fades'),spacing=4))
        add('Mask',self._group(self.faces_panel,self.brush_edit,brush_form,overlay_row,self.overlay_colour,self.overlay_hide,self.mask_view_check,self.reset_mask_button,hist,spacing=6))
        add('Files',self._group(*maintenance),expanded=False)
        il.addStretch(1)
        self.controls_scroll=QScrollArea(); self.controls_scroll.setWidgetResizable(True); self.controls_scroll.setFrameShape(QFrame.Shape.NoFrame); self.controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff); self.controls_scroll.setWidget(inner)
        self.controls_scroll.setProperty('role','column'); self.controls_scroll.setMinimumWidth(290); self.controls_scroll.setMaximumWidth(440); self.controls_dock=self.controls_scroll
        ll.addWidget(self.controls_scroll,3)
        # W35 (S9): History below the controls in the left column
        self.history_panel=HistoryPanel(); self.history_section=Section('History',self.history_panel)
        self.history_panel.restore_requested.connect(self._restore_history); self.history_panel.snapshot_requested.connect(self._snapshot_history)
        self.adjust_controls.extend((self.history_panel.list,self.history_panel.snapshot_button))
        ll.addWidget(self.history_section,0)
        # no right column: controls moved into the left column (note 20)
        main=QSplitter(Qt.Orientation.Horizontal); main.setChildrenCollapsible(False); main.setHandleWidth(4); main.addWidget(left); main.addWidget(centre)
        main.setStretchFactor(0,0); main.setStretchFactor(1,1); main.setSizes([330,900]); self.main_splitter=main
        self.deps_banner=DepsBanner(self.dependency_list,redownload,redownload_all)
        root=_plain(QWidget()); rl=QVBoxLayout(root); rl.setContentsMargins(0,0,0,0); rl.setSpacing(0); rl.addWidget(self.deps_banner); rl.addWidget(main,1)
        self.setCentralWidget(root)

    def _toggle_view(self,name,shown):
        self.viewport_docks[name].setVisible(shown)
        if name=='full' and shown and self.link_pan_check.isChecked() and self.inset_center is not None:
            # W07: catch the hidden full frame up with the inset's centre/zoom once it is shown again
            self.full_view.center=self.inset_center; self.full_view.zoom=self.inset_view.zoom; self.full_view.update()
        self._save_settings()
    def _pane_footer(self,slider_footer,zoom):
        """Pane footer: before/after slider row above the zoom row (notes 3, 5)."""
        box=QWidget(); v=QVBoxLayout(box); v.setContentsMargins(0,0,0,0); v.setSpacing(2); v.addWidget(slider_footer); v.addWidget(zoom)
        return box
    def _zoom_requested(self,view,other,pct):
        """Apply a zoom request to `view`; with link pan/zoom on, the other view takes the same zoom factor (as pan does)."""
        applied=view.set_scale_percent(pct)
        if applied is not None and self.link_pan_check.isChecked():
            other.zoom=view.zoom; other.update(); other.emit_scale()
    def _full_images_changed(self):
        """Footer divider only when an 'after' image exists; a stale marker has no meaning without one."""
        self.full_footer.setVisible(self.full_view.after is not None)
        if self.full_view.after is None: self._clear_full_stale()
    def _mark_full_stale(self):
        if self.full_view.after is not None and not self._full_stale:
            self._full_stale=True; self.full_view.set_badge('stale','Settings changed - preview out of date')
    def _clear_full_stale(self):
        self._full_stale=False; self.full_view.set_badge('stale',None)

    def _build_menu(self):
        menu=self.menuBar().addMenu('File'); a=menu.addAction('Open RAW…'); a.triggered.connect(self.open_raw)
        menu.addSeparator(); ex=menu.addAction('Exit'); ex.setShortcut(QKeySequence('Ctrl+Q')); ex.triggered.connect(lambda _=False:self.request_exit())
        self._closing=False; self._exit_timer=QTimer(self); self._exit_timer.setInterval(200); self._exit_timer.timeout.connect(self._exit_wait_tick)
        settings=self.menuBar().addMenu('Settings / Help')
        r=settings.addAction(M.MENU_RESET_PREFS_TEXT); r.triggered.connect(self.reset_preferences)
        b=settings.addAction(M.MENU_APP_DATA_TEXT); b.triggered.connect(self.open_app_folder)
        i=settings.addAction(M.MENU_INSTALL_TEXT); i.triggered.connect(self.open_install_folder)
        # W36: state files live under File (after Open RAW, before Exit). Shortcuts checked in tests.
        for text,key,slot in ((M.MENU_SAVE_STATE_TEXT,'Ctrl+S',self.save_state),(M.MENU_SAVE_STATE_AS_TEXT,'Ctrl+Shift+S',self.save_state_as),(M.MENU_LOAD_STATE_TEXT,'Ctrl+Shift+O',self.load_state)):
            act=QAction(text,self); act.setShortcut(QKeySequence(key)); act.triggered.connect(lambda _=False,s=slot:s()); menu.insertAction(ex,act)
        self._pending_state=None

    # ---- W36 state files -------------------------------------------------------------------------
    def _state_dir(self):
        from app.wp_appfiles import states as S
        return S.states_dir(self._frame_key[1] if self._frame_key else self.services.frames.frame_dir_for(self.raw_path))

    def _state_raw_identity(self):
        st=os.stat(self.raw_path)
        return dict(raw_name=os.path.basename(self.raw_path),raw_size=st.st_size,raw_mtime=st.st_mtime,raw_path=self.raw_path)

    def _current_settings_json(self):
        from app.contracts.params import ViewportState
        from app.wp_frames.store import _settings_to_json
        vp=ViewportState(show_navigator=self.show_checks['navigator'].isChecked(),show_inset=self.show_checks['inset'].isChecked(),show_full=self.show_checks['full'].isChecked(),link_pan_zoom=self.link_pan_check.isChecked(),inset_center=self.inset_center,before_after_inset=self.inset_slider.value()/100,before_after_full=self.full_slider.value()/100)
        brush=BrushSettings(self.brush_size.value(),self.brush_feather.value(),self.brush_opacity.value(),self.gray_value.value())
        return _settings_to_json(FrameSettings(self.params,vp,brush,self.brush_mode))

    def _current_mask_copy(self):
        return np.array(self.services.mask.mask,dtype=np.float32,copy=True)

    def _write_state_file(self,path,allow_overwrite=False):
        from app.wp_appfiles import states as S
        return S.write_state(path,**self._state_raw_identity(),settings=self._current_settings_json(),mask=self._current_mask_copy(),app_version=APP_VERSION,allow_overwrite=allow_overwrite)

    def save_state(self):
        from app.wp_appfiles import states as S
        if not self._state_ready(): return
        try: path=self._write_state_file(self._state_dir()/S.new_state_name(os.path.splitext(os.path.basename(self.raw_path))[0]))
        except (OSError,S.StateError,ContractViolation) as exc: QMessageBox.warning(self,'Save state',str(exc)); return
        self.statusBar().showMessage(f'State saved: {path.name}',8000)

    def save_state_as(self):
        from app.wp_appfiles import states as S
        if not self._state_ready(): return
        path,_=QFileDialog.getSaveFileName(self,'Save state as',str(self._state_dir()),'DBLR state (*%s)'%S.STATE_EXT)
        if not path: return
        if not path.endswith(S.STATE_EXT): path+=S.STATE_EXT
        if os.path.exists(path) and not _ask_destructive(self,'Save state as',f'Replace {os.path.basename(path)}?'): return
        try: self._write_state_file(Path(path),allow_overwrite=True)
        except (OSError,S.StateError,ContractViolation) as exc: QMessageBox.warning(self,'Save state as',str(exc)); return
        self.statusBar().showMessage(f'State saved: {os.path.basename(path)}',8000)

    def _state_ready(self):
        if not self.raw_path or self.frame is None:
            QMessageBox.information(self,'Save state',M.STATE_NOTHING_TEXT); return False
        return True

    def load_state(self):
        from app.wp_appfiles import states as S
        start=str(self._state_dir()) if self.raw_path else ''
        path,_=QFileDialog.getOpenFileName(self,'Load state',start,'DBLR state (*%s)'%S.STATE_EXT)
        if not path: return
        expected=tuple(self.image_shape) if (self.raw_path and self.image_shape is not None) else None
        try: st=S.read_state(path,expected_shape=expected)
        except S.StateError as exc: QMessageBox.warning(self,'Load state',str(exc)); return
        if not self.raw_path:
            # Rule (c): no frame open -> open the RAW recorded in the state if it exists, else ask for one. Normal open path; RAW is only read.
            local=_is_local_abs_path(st.raw_path)  # untrusted path from the file: no UNC/device/relative path may reach the filesystem (NTLM leak)
            raw=st.raw_path if (local and os.path.isfile(st.raw_path)) else ''
            if not raw:
                raw,_=QFileDialog.getOpenFileName(self,'Open the RAW for this state',os.path.dirname(st.raw_path) if local else '','RAW files (*.rw2 *.raw *.nef *.cr2 *.cr3 *.arw);;All files (*)')
            if not raw or not self._open_raw_path(raw): return
            if self.image_shape is not None:
                try: st=S.read_state(path,expected_shape=tuple(self.image_shape))
                except S.StateError as exc: QMessageBox.warning(self,'Load state',str(exc)); return
        ident=self._state_raw_identity()
        if (st.raw_name,st.raw_size)!=(ident['raw_name'],ident['raw_size']):
            box=QMessageBox(self); box.setText(M.state_mismatch_text(st.raw_name,ident['raw_name']))
            cancel=box.addButton(M.STATE_CANCEL,QMessageBox.ButtonRole.RejectRole); apply_any=box.addButton(M.STATE_APPLY_ANYWAY,QMessageBox.ButtonRole.AcceptRole)
            box.setDefaultButton(cancel); box.exec()
            if box.clickedButton() is not apply_any: return
        if self._probe is None or self._probe.status!=FrameStatus.COMPLETE:
            box=QMessageBox(self); box.setText(M.STATE_UNPROCESSED_TEXT)
            cancel=box.addButton(M.STATE_CANCEL,QMessageBox.ButtonRole.RejectRole); go=box.addButton(M.STATE_PROCESS_AND_APPLY,QMessageBox.ButtonRole.AcceptRole)
            box.setDefaultButton(cancel); box.exec()
            if box.clickedButton() is not go: return
            self._pending_state=(self._frame_key or (self.raw_path,self.services.frames.frame_dir_for(self.raw_path)),st)
            self.statusBar().showMessage(M.STATE_HELD_TEXT,8000)
            if not self._busy: self.start_processing()
            return
        self._apply_state(st)

    def _apply_pending_state(self):
        pending=getattr(self,'_pending_state',None); self._pending_state=None
        if pending is None: return
        key,st=pending
        if key!=self._frame_key: return
        self._apply_state(st)

    def _apply_state(self,st):
        from app.contracts.mask import MaskPatch
        from app.contracts.params import Rect
        from app.wp_appfiles import states as S
        from app.wp_frames.store import _settings_from_json
        try:
            settings=_settings_from_json(st.settings)
        except Exception as exc: QMessageBox.warning(self,'Load state',str(exc)); return
        before=self._current_mask_copy()
        if before.shape!=st.mask.shape: QMessageBox.warning(self,'Load state',f'Mask shape {st.mask.shape} does not match this frame {before.shape}.'); return
        try: S.write_backup(Path(self._state_dir()).parent,**self._state_raw_identity(),settings=self._current_settings_json(),mask=before,app_version=APP_VERSION)
        except S.StateError: QMessageBox.warning(self,'Load state',M.STATE_BACKUP_FAILED_TEXT); return
        H,W=before.shape
        patch=MaskPatch(rect=Rect(0,0,W,H),before=before,after=np.array(st.mask,dtype=np.float32,copy=True),nbytes=before.nbytes+st.mask.nbytes)
        self._load_settings(settings)
        rect=self.services.mask.apply_patch(patch,'redo'); self.services.history.push(patch)
        self._persist_mask_change(rect); self._save_settings()
        rec=getattr(self,'record_history',None)  # W35 history step 'Load state' (absent until W35 is merged)
        if rec is not None: rec('Load state')
        self.statusBar().showMessage(M.STATE_APPLIED_TEXT,8000)

    def request_exit(self):
        """W18: the one exit path (File > Exit, Ctrl+Q, window X). Asks only when work would be lost or cut short."""
        if self._closing: return
        blockers=self._exit_blockers()
        if not blockers:
            self._exit_now(); return
        choice=self._ask_exit(blockers)
        if choice=='cancel':
            self.cancel_job()
            job=getattr(self,'job',None)
            if 'job' in blockers and job is not None: job.wait(timeout=_QUIESCE_TIMEOUT_S)
            self._exit_now()
        elif choice=='wait':
            self._exit_timer.start()   # exit as soon as nothing is running any more
    def _exit_blockers(self):
        """Work that a close would cut short: 'job', 'preview', 'export'."""
        blockers=[]; owner=self._busy_owner; job=getattr(self,'job',None); thread=getattr(self,'_render_thread',None)
        if owner and owner[0]=='job' and owner[1]==self._job_generation and job is not None: blockers.append('job')  # until the 'done' event is handled: a process that already exited is not committed yet (commit_processing runs in the UI handler)
        if owner and owner[0]=='preview' and thread is not None and thread.isRunning(): blockers.append('preview')
        if any(not f.done() for f in self._export_futures): blockers.append('export')
        return blockers
    def _ask_exit(self,blockers):
        """Dialog for at-risk exit. Returns 'wait', 'cancel' or 'stay'. Cancel is offered only when a job or preview can be cancelled."""
        names={'job':'a frame is being processed','preview':'a full preview is rendering','export':'an export is writing a file'}
        box=QMessageBox(self); box.setWindowTitle('Exit DBLR')
        box.setText('Still running: '+', '.join(names[b] for b in blockers)+'.')
        wait=box.addButton('Wait', QMessageBox.ButtonRole.AcceptRole)
        cancel=None
        if 'job' in blockers: cancel=box.addButton('Cancel job and exit', QMessageBox.ButtonRole.DestructiveRole)
        elif 'preview' in blockers: cancel=box.addButton('Cancel preview and exit', QMessageBox.ButtonRole.DestructiveRole)
        stay=box.addButton('Stay', QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(stay); box.setEscapeButton(stay)
        box.exec()
        clicked=box.clickedButton()
        if clicked is wait: return 'wait'
        if cancel is not None and clicked is cancel: return 'cancel'
        return 'stay'
    def _exit_wait_tick(self):
        if self._exit_blockers(): return
        self._exit_timer.stop(); self._exit_now()
    def _exit_now(self):
        """Quiesce, flush prefs and frame settings, drop history, close. Same steps for every exit route."""
        self._closing=True; self._exit_timer.stop()
        self._quiesce(_QUIESCE_TIMEOUT_S)
        self.flush_preferences(); self._save_window_geometry()
        if self.raw_path and self._frame_key: self._save_settings()
        self.services.history.clear()
        self.close()
    def resizeEvent(self,event):
        """W44: after a size change settles (maximize, monitor move), repaint the whole window once. On the 5120x2160 monitor the inset kept a
        stale partial paint (only its left strip drawn) and the left panel showed a transient black rectangle."""
        super().resizeEvent(event)
        if not hasattr(self,'inset_view'): return  # still building
        timer=getattr(self,'_resize_repaint_timer',None)
        if timer is None:
            timer=self._resize_repaint_timer=QTimer(self); timer.setSingleShot(True); timer.setInterval(RESIZE_REPAINT_DELAY_MS); timer.timeout.connect(self._repaint_after_resize)
        timer.start()
    def _repaint_after_resize(self):
        for view in (self.inset_view,self.full_view,self.navigator): view.update()
        self.repaint()
    def closeEvent(self,event):
        if self._closing:
            self._compare_teardown(); event.accept(); return
        event.ignore(); QTimer.singleShot(0,self.request_exit)  # Qt ignores close() re-entered from closeEvent
    def _update_frame_info(self):
        """Fill the Frame section from the open frame. No ISO: CameraIdentity has no ISO field (reported in W13 report)."""
        path=self.raw_path; probe=getattr(self,'_probe',None)
        if not path:
            self.frame_name.setText(M.FRAME_NONE_TEXT); self.frame_camera.setText(''); self.frame_state.setText(''); self.frame_cache.setText(''); return
        self.frame_name.setText(Path(path).name)
        try:
            ident=self.services.raw.camera_identity(path); self.frame_camera.setText(f'{ident.make} {ident.model}'.strip())
        except Exception:
            self.frame_camera.setText('')
        self.frame_state.setText(status_text(probe.status) if probe is not None else '')
        nbytes=0
        if probe is not None:
            try: nbytes=self.services.frames.model_output_bytes(probe.frame_dir)
            except Exception: nbytes=0
        self.frame_cache.setText(M.frame_cache_text(nbytes))

    def _update_deps(self,statuses=None):
        try:
            if statuses is None: statuses=self.services.deps.check()
            badge=self.services.deps.badge(statuses)
        except Exception:
            return
        self._badge=badge; self.dependency_list.clear()
        for status in badge.problems:
            size=f'{status.item.bytes} B' if status.item.bytes is not None else 'size unknown'
            self.dependency_list.addItem(f'{status.item.key}: {status.item.label} ({size}) — {status_text(status.state)}')
        count=len(badge.problems)
        if not count: self._deps_attempted=False
        self.warning_badge.setText(M.DEPS_MISSING_TEXT.format(n=count) if badge.visible else M.DEPS_OK_TEXT)
        self.warning_badge.setProperty('badge',bool(badge.visible))
        self.warning_badge.style().unpolish(self.warning_badge); self.warning_badge.style().polish(self.warning_badge)
        self.deps_banner.set_problems(count,self._deps_attempted)
        process_missing=Feature.PROCESS in badge.disabled_features
        self.process_button.setToolTip(M.DEPS_PROCESS_TIP if process_missing else '')
        self.process_button.setText('Redownload dependencies' if process_missing else 'Process new frame')
        probe=getattr(self,'_probe',None)
        can_process=bool(self.raw_path and not self._busy and getattr(probe,'status',None)!=FrameStatus.COMPLETE and self._conflict_detail(probe) is None)
        self.process_button.setEnabled(True if process_missing else can_process)

    def _load_settings(self,settings):
        self.params=settings.params; self.brush=settings.brush; self.brush_mode=settings.brush_mode
        for key,slider in self.sliders.items():
            slider.blockSignals(True); slider.setValue(round(getattr(self.params,key)*1000)); slider.blockSignals(False); slider.valueChanged.emit(slider.value()) if False else None; self._refresh_value(key)
        vp=settings.viewports  # W16A: show_* and link_pan_zoom are app-wide (preferences); per-frame file only restores geometry below
        self.brush_mode_combo.setCurrentText(self.brush_mode.value.title())
        self.brush_size.setValue(self.brush.size_px); self.brush_feather.setValue(self.brush.feather_px); self.brush_opacity.setValue(self.brush.opacity); self.gray_value.setValue(self.brush.gray_value)
        if vp.inset_center:
            centre=self._clamp_center(vp.inset_center)
            if centre is not None: self.inset_center=centre
        self.inset_slider.setValue(round(vp.before_after_inset*100)); self.full_slider.setValue(round(vp.before_after_full*100))

    def _refresh_value(self,key):
        s=self.sliders[key]; step=SLIDER_RANGES[key][2]; d=0 if step>=1 else (3 if step<.01 else 2); self.slider_values[key].setText(f'{s.value()/1000:.{d}f}')

    def _save_settings(self):
        if not self.raw_path or not self._ready:return
        from app.contracts.params import ViewportState
        try:
            vp=ViewportState(show_navigator=self.show_checks['navigator'].isChecked(),show_inset=self.show_checks['inset'].isChecked(),show_full=self.show_checks['full'].isChecked(),link_pan_zoom=self.link_pan_check.isChecked(),inset_center=self.inset_center,before_after_inset=self.inset_slider.value()/100,before_after_full=self.full_slider.value()/100)
            brush=BrushSettings(self.brush_size.value(),self.brush_feather.value(),self.brush_opacity.value(),self.gray_value.value())
            self.services.frames.save_settings(self.services.frames.frame_dir_for(self.raw_path),FrameSettings(self.params,vp,brush,self.brush_mode))
        except ContractViolation as exc: self.statusBar().showMessage(M.settings_not_saved(exc),8000)

    def open_raw(self):
        path,_=QFileDialog.getOpenFileName(self,'Open RAW','','RAW files (*.rw2 *.raw *.nef *.cr2 *.cr3 *.arw);;All files (*)')
        if not path:return
        self._open_raw_path(path)

    def _open_raw_path(self,path):
        """The normal open path (also used by W36 Load state with no frame open). Returns True when a frame is open afterwards. Never writes the RAW."""
        try:self.services.raw.validate_input(path)
        except Exception as e: QMessageBox.warning(self,'Cannot open RAW',user_message(e)); return False
        if self._busy and getattr(self,'job',None) is not None:self.cancel_job()
        self._reset_frame_state(); self.info_label.setText(''); self.raw_path=path; probe=self.services.frames.probe(path); self._probe=probe  # W47/D4: stale conflict text never survives a frame change
        conflict=self._conflict_detail(probe)
        if conflict is not None:
            self._show_cache_conflict(conflict,probe.frame_dir); self.raw_path=None; return False
        if probe.status in (FrameStatus.INCOMPLETE,FrameStatus.STALE_SCHEMA,FrameStatus.CORRUPT_MASK,FrameStatus.CORRUPT_SETTINGS):
            if _ask_destructive(self,'Recover frame data',M.recover_prompt(probe.status)):
                if not self._release_frame_refs(): QMessageBox.warning(self,'Redo processing',_BUSY_TEXT)
                else:
                    try:self.services.frames.discard_for_redo(probe.frame_dir,True); probe.status=FrameStatus.NEW
                    except (FrameFolderError,OSError) as exc:QMessageBox.warning(self,'Redo processing',user_message(exc))
        if probe.status==FrameStatus.NEW: self._apply_new_frame_defaults(); self._set_inset_side(INSET_SIZE_PX,save=False)
        else: self._set_inset_side(self.services.frames.load_ext_params(probe.frame_dir).inset_side_px,save=False)
        if probe.status==FrameStatus.COMPLETE:
            saved_settings=self.services.frames.load_settings(probe.frame_dir); saved_mask=self.services.frames.load_mask(probe.frame_dir)
            self._load_settings(saved_settings); self.set_frame(self.services.frames.load_arrays(probe.frame_dir),path,probe.frame_dir)
            self.mask=saved_mask; self.services.mask.reset(self.frame.auto_mask,saved_mask); self._update_overlay(); self._request_render()
        elif probe.status==FrameStatus.CACHE_CLEARED:
            self._load_settings(self.services.frames.load_settings(probe.frame_dir)); self.mask=self.services.frames.load_mask(probe.frame_dir)
        self.camera_warning.setText(self.services.raw.camera_identity(path).warning); self._update_frame_info()
        self.open_processing_data_folder_button.setVisible(probe.status==FrameStatus.COMPLETE)
        self.process_button.setEnabled(probe.status!=FrameStatus.COMPLETE or Feature.PROCESS in self._badge.disabled_features)
        self._update_deps()
        # Spec 4.1: a NEW frame is processed automatically; the button remains the fallback (VRAM check and cancel live in start_processing).
        if probe.status==FrameStatus.NEW and Feature.PROCESS not in self._badge.disabled_features and not self._busy:self.start_processing()
        self._refresh_pane_text()
        return self.raw_path is not None

    def _reset_frame_state(self):
        old_preview=('preview',self._preview_generation)
        if self._busy_owner==old_preview:self._elapsed_timer.stop(); self._set_busy(False,old_preview)
        self._job_generation+=1; self._preview_generation+=1
        self.inset_view.set_badge('busy',None); self.full_view.set_badge('busy',None)
        if getattr(self,'_render_cancel',None) is not None and getattr(self,'_render_thread',None) is not None and self._render_thread.isRunning():self._render_cancel.cancelled=True
        self._render_generation+=1; self._render_timer.stop(); self._ready=False
        self._history_close()
        self.mask_view_check.setChecked(False)  # W28: mask view is session-only, cleared with the frame
        self.raw_path=None; self.frame=None; self.mask=None; self.image_shape=None; self._frame_key=None; self._probe=None; self._pending_state=None
        self.inset_center=None; self._clear_inset_error(); self.ext_params=V1_EXT_PARAMS; self._bokeh_wait_for=None; self.inset_view.set_badge('bokeh',None)
        self._inset_pending=False; self._full_bokeh_src=None; self._full_bokeh=None  # W38
        self._update_frame_info(); self._refresh_pane_text()
        self.services.history.clear(); self.services.mask.reset(np.zeros((1,1),np.float32))
        self.navigator.set_view(np.zeros((1,1,3),np.float32)); self.inset_view.set_images(None); self.inset_view.set_overlay(None,'#ff3b30',.35,False); self.inset_view.set_bokeh(None); self.full_view.set_bokeh(None)
        self.full_view.set_images(None); self._full_images_changed(); self.export_button.setEnabled(False); self.open_processing_data_folder_button.setVisible(False)
        self._set_busy(False)

    def set_frame(self,frame,raw_path=None,frame_dir=None):
        if raw_path:self.raw_path=raw_path
        self._clear_inset_error()
        self.frame=frame; self._frame_key=(raw_path or self.raw_path,frame_dir or (self.services.frames.frame_dir_for(raw_path or self.raw_path) if (raw_path or self.raw_path) else None)); self.image_shape=frame.view.shape[:2]; self.mask=getattr(frame,'auto_mask',None)
        self._history_open(self._frame_key[1])
        if self.mask is None:self.mask=np.zeros(self.image_shape,np.float32)
        self.ext_params=self._load_ext_params(self._frame_key[1]); self._bokeh_wait_for=None; self.inset_view.set_badge('bokeh',None); self._sync_bokeh_controls(); self._sync_faces()
        self.services.mask.reset(self.mask)
        self.inset_view.brush_enabled=self.brush_edit.isChecked()
        h,w=self.image_shape
        stored=self.inset_center; centre=self._clamp_center(stored) if stored is not None else None
        if centre is None: centre=(w/2,h/2)
        self.inset_center=centre
        self.navigator.set_view(frame.view,self.services.region.thumbnail(frame.view,1024))
        self.navigator.set_center(self.inset_center,self.image_shape)
        self.inset_view.set_center(self.inset_center); self.full_view.center=self.inset_center
        self.full_view.set_images(frame.view,None); self._full_images_changed()
        self._request_render(); self._ready=True; self._set_busy(False); self.export_button.setEnabled(bool(self.raw_path and self.raw_path==self._frame_key[0] and self._export_allowed()))
        if stored is not None and centre!=tuple(stored): self._save_settings()

    def _clamp_center(self,point,shape=None):
        """Clamp an (x, y) image-pixel centre to the frame bounds. None if point is not a finite pair; unclamped if no frame shape is known yet."""
        try: x,y=float(point[0]),float(point[1])
        except (TypeError,ValueError,IndexError): return None
        if not (np.isfinite(x) and np.isfinite(y)): return None
        shape=self.image_shape if shape is None else shape
        if shape is None: return (x,y)
        h,w=shape; return (min(max(x,0.),float(w)),min(max(y,0.),float(h)))
    def _conflict_detail(self,probe):
        """Probe detail naming the RAW that owns this frame folder, or None."""
        if probe is None or probe.status!=FrameStatus.UNWRITABLE: return None
        return next((d for d in probe.details if d.startswith(_CACHE_CONFLICT_PREFIX)),None)
    def _show_cache_conflict(self,detail,frame_dir):
        """Note 36 / W20: foreign folder -> dialog with "Open that folder" and "Cancel" only. The store never clears
        a folder it does not own (_guard), so no clear button is offered. Returns True when the open may continue."""
        text=user_message(FrameFolderError(detail,frame_dir)); self.info_label.setText(text)
        if ask_cache_conflict(self,text)=='open':
            try: os.startfile(str(Path(frame_dir).parent))
            except OSError as exc: logging.getLogger('deblur').warning('open folder failed: %r',exc)
        return False
    def _export_allowed(self):
        probe=getattr(self,'_probe',None)
        return probe is None or probe.status==FrameStatus.COMPLETE
    def _show_inset_error(self,message):
        self._inset_error_text=M.inset_failed_text(message); self.info_label.setText(self._inset_error_text)
    def _clear_inset_error(self):
        """Clear the inset failure label only if it is still the one this window set; newer errors stay."""
        if self._inset_error_text is not None and self.info_label.text()==self._inset_error_text: self.info_label.setText('')
        self._inset_error_text=None

    def _navigator_moved(self,point):
        centre=self._clamp_center(point)
        if centre is None: return
        self.inset_center=centre; self.navigator.set_center(centre,self.image_shape); self.inset_view.set_center(centre); self._request_render(); self._save_settings()
    def _inset_panned(self,point):
        if self.frame is None:return
        centre=self._clamp_center(point)
        if centre is None:return
        self.inset_center=centre; self.navigator.set_center(centre,self.image_shape)  # notes 17: white box follows the inset drag
        if tuple(point)!=centre: self.inset_view.center=centre; self.inset_view.update()
        if self.link_pan_check.isChecked() and not self.full_dock.isHidden():self.full_view.center=centre; self.full_view.zoom=self.inset_view.zoom; self.full_view.update()
        self._request_render(); self._save_settings()
    def _full_panned(self,point):
        centre=self._clamp_center(point)
        if centre is None:return
        if tuple(point)!=centre: self.full_view.center=centre; self.full_view.update()
        if self.link_pan_check.isChecked():self.inset_center=centre; self.navigator.set_center(centre,self.image_shape); self.inset_view.center=centre; self.inset_view.zoom=self.full_view.zoom; self.inset_view.update(); self._request_render(); self._save_settings()
    def _set_split(self,view,value,final=True,slider=None):
        view.split=value/100; view.update()
        if slider is not None:
            slider.blockSignals(True); slider.setValue(round(value)); slider.blockSignals(False)
        if final: self._save_settings()
    def _clamp_fade(self,key,value):
        """Keep fade start < end: the moved slider stops one supported step short of its partner (signals blocked); returns the applied value."""
        pair=_FADE_PAIRS.get(key)
        if pair is None:return value
        partner,sign=pair; slider=self.sliders[key]; step=max(1,round(SLIDER_RANGES[key][2]*1000)); other=self.sliders[partner].value(); raw=round(value*1000)
        if (raw<other) if sign<0 else (raw>other):return value
        clamped=min(max(other+sign*step,slider.minimum()),slider.maximum())
        slider.blockSignals(True); slider.setValue(clamped); slider.blockSignals(False); self._refresh_value(key)
        return clamped/1000
    def _slider_changed(self,key,value): value=self._clamp_fade(key,value); self.params=replace(self.params,**{key:float(value)}); self._mark_full_stale(); self._request_render(); self._slider_release=(time.perf_counter(),self._render_generation); self._save_settings()
    def _slider_released(self): self._slider_release=(time.perf_counter(),self._render_generation); self.record_history()
    def _reset_keys(self,keys):
        """Note 33: reset only the listed controls to GainParams defaults. Defaults keep fade start < end. W33: bokeh_protect (ExtParams) resets to its factory value."""
        from app.contracts.params import ExtParams
        defaults=GainParams(); gain_keys=[k for k in keys if k!=BOKEH_KEY]
        self._set_params(replace(self.params,**{k:getattr(defaults,k) for k in gain_keys})); self._mark_full_stale()
        if BOKEH_KEY in keys: value=ExtParams().bokeh_protect; self._set_bokeh_slider(value); self._apply_bokeh(value,save=True)
        self._request_render(); self._slider_release=(time.perf_counter(),self._render_generation); self._save_settings(); self.record_history('Reset')
    def _save_default_keys(self,keys):
        """Note 19 / S7: store the listed live values as NEW-frame defaults; other saved keys kept; open frame unchanged. W33: bokeh goes to preferences_ext.json."""
        try:
            appfiles=self.services.appfiles; gain_keys=[k for k in keys if k!=BOKEH_KEY]
            if gain_keys:
                prefs=appfiles.load_preferences(); values={k:getattr(self.params,k) for k in gain_keys}
                appfiles.save_preferences(replace(prefs,default_params=replace(prefs.default_params,**values)))
            if BOKEH_KEY in keys:
                appfiles.save_ext_preferences(replace(appfiles.load_ext_preferences(),bokeh_protect=self.bokeh_slider.value()/1000))
        except Exception as exc:logging.getLogger('deblur').warning('save default failed: %r',exc); self.statusBar().showMessage('Could not save defaults',8000); return
        self.statusBar().showMessage('Saved as my default',4000)
    def _reset_to_default_keys(self,keys):
        """Note 19 / S7: reset only the listed open-frame controls to the saved defaults. W33: bokeh from preferences_ext.json."""
        try:
            saved=self.services.appfiles.load_preferences().default_params; gain_keys=[k for k in keys if k!=BOKEH_KEY]
            ext_value=self.services.appfiles.load_ext_preferences().bokeh_protect if BOKEH_KEY in keys else None
        except Exception as exc:logging.getLogger('deblur').warning('preferences unreadable: %r',exc); self.statusBar().showMessage(M.PREFERENCES_UNREADABLE_TEXT,8000); return
        self._set_params(replace(self.params,**{k:getattr(saved,k) for k in gain_keys}))
        if ext_value is not None: self._set_bokeh_slider(ext_value); self._apply_bokeh(ext_value,save=True)
        self._request_render(); self._slider_release=(time.perf_counter(),self._render_generation); self._save_settings(); self.record_history('Reset to my default')
    def _paint_mode_changed(self,enabled):
        """Note 15: 'Paint mode' badge on the inset whenever Edit mask is on (overlay hidden or not); crosshair cursor."""
        self.inset_view.brush_enabled=enabled
        self.inset_view.set_badge('paint','Paint mode' if enabled else None)
        if enabled:self.inset_view.setCursor(Qt.CursorShape.CrossCursor)
        else:self.inset_view.unsetCursor()
    # ----- W35 history panel (S9, note 38): param states per open frame, saved to param_history.json in the frame folder
    def _history_params(self):
        """GainParams fields plus bokeh_protect (ExtParams, W33) so the bokeh slider gets history steps and restores."""
        return {**asdict(self.params), BOKEH_KEY: float(self.ext_params.bokeh_protect)}

    def _history_open(self,frame_dir):
        self._history_flush(); self._history_timer.stop()
        self._history_file=os.path.join(frame_dir,HISTORY_FILE) if frame_dir else None
        self._param_history=load_history_file(self._history_file) if self._history_file else ParamHistory()
        self._compare_params=None; self._cancel_compare(); self._inset_last=None
        self._history_last=self._history_params(); self._refresh_history_panel()

    def _history_close(self):
        self._history_flush(); self._history_timer.stop()
        self._history_file=None; self._param_history=ParamHistory(); self._history_last=None; self._compare_params=None; self._cancel_compare(); self._inset_last=None; self._refresh_history_panel()

    def _history_flush(self):
        if self._history_file and self._param_history.dirty:
            try: write_history_file(self._history_file,self._param_history)
            except OSError as exc: logging.getLogger('deblur').warning('history save failed: %r',exc)

    def record_history(self,prefix=None):
        """One param step when the open frame's params changed since the last step (W31). Returns True if a step was added. W36 may call this too."""
        if not self._ready or self.frame is None or self._history_last is None: return False
        now=self._history_params()
        if now==self._history_last: return False
        text=history_labels(self._history_last,now); label=f'{prefix}: {text}' if prefix else text
        self._history_last=now
        appended=self._param_history.record(label,now)
        if appended: self._history_timer.start(); self._refresh_history_panel()
        return appended

    def _restore_history(self,index):
        if not self._ready or self.frame is None: return
        try: values=self._param_history.restore(index)
        except IndexError: return
        names={f.name for f in fields(GainParams)}
        self._set_params(replace(self.params,**{k:v for k,v in values.items() if k in names}))
        if BOKEH_KEY in values: self._set_bokeh_slider(values[BOKEH_KEY]); self._apply_bokeh(values[BOKEH_KEY],save=True)
        self._mark_full_stale(); self._request_render(); self._slider_release=(time.perf_counter(),self._render_generation); self._save_settings()
        self._history_last=self._history_params(); self._history_timer.start(); self._refresh_history_panel()

    def _snapshot_history(self):
        if not self._ready or self.frame is None: return
        self.record_history()
        name,ok=QInputDialog.getText(self,'Snapshot','Name for this snapshot:')
        if not ok or not name.strip(): return
        try: self._param_history.snapshot(name,self._history_params())
        except ValueError: return
        self._history_timer.start(); self._refresh_history_panel()

    def _refresh_history_panel(self):
        self.history_panel.set_entries(self._param_history.entries); self._refresh_compare_combo()
    # ----- W37 compare with a history state or snapshot (S9, note 38). Original = the unprocessed before side (no extra render).
    def _build_compare_controls(self):
        self._compare_options=[None]; self._compare_params=None; self._compare_hold=False
        self._compare_future=None; self._compare_meta=None; self._compare_cache=None; self._inset_last=None
        self.compare_combo=QComboBox(); self.compare_combo.addItem(M.COMPARE_ORIGINAL); self.compare_combo.setToolTip(COMPARE_TIPS['combo'])
        self.compare_combo.currentIndexChanged.connect(self._compare_selected)
        self.compare_hold_button=QPushButton(M.COMPARE_HOLD_TEXT); self.compare_hold_button.setToolTip(COMPARE_TIPS['hold'])
        self.compare_hold_button.pressed.connect(lambda:self._set_compare_hold(True)); self.compare_hold_button.released.connect(lambda:self._set_compare_hold(False))
        app=QApplication.instance(); self._compare_app=app
        self._compare_filter=CompareHoldFilter(self); app.installEventFilter(self._compare_filter)
        app.focusChanged.connect(self._compare_focus_changed); app.applicationStateChanged.connect(self._compare_app_state)
    def _compare_teardown(self):
        app=getattr(self,'_compare_app',None)
        if app is None: return
        self._compare_app=None; app.removeEventFilter(self._compare_filter)
        for sig,slot in ((app.focusChanged,self._compare_focus_changed),(app.applicationStateChanged,self._compare_app_state)):
            try: sig.disconnect(slot)
            except (RuntimeError,TypeError): pass
    def _compare_focus_changed(self,old,new):
        # W50: a focus change caused by the press itself (the button takes focus, the window activates, a tooltip pops) must not cancel a hold
        # the mouse still keeps: the button's own `released` ends it. A key hold has no such owner and still ends on any focus change.
        if self._compare_hold and self.compare_hold_button.isDown(): return
        self._set_compare_hold(False)
    def _compare_app_state(self,state):
        if state!=Qt.ApplicationState.ApplicationActive: self._set_compare_hold(False)
    def _inset_footer(self,slider_footer):
        box=QWidget(); v=QVBoxLayout(box); v.setContentsMargins(0,0,0,0); v.setSpacing(2); v.addWidget(slider_footer)
        row=QWidget(); h=QHBoxLayout(row); h.setContentsMargins(8,0,8,0); h.setSpacing(8)
        label=QLabel(M.COMPARE_LABEL); label.setProperty('role','muted'); h.addWidget(label); h.addWidget(self.compare_combo,1); h.addWidget(self.compare_hold_button)
        v.addWidget(row); return box
    def _refresh_compare_combo(self):
        entries=self._param_history.entries
        options=[None]+[e.params for e in reversed(entries)]
        texts=[M.COMPARE_ORIGINAL]+[(SNAPSHOT_MARK+e.label) if e.snapshot is not None else e.label for e in reversed(entries)]
        sel=0
        if self._compare_params is not None: sel=next((i for i,p in enumerate(options) if p==self._compare_params),0)
        self.compare_combo.blockSignals(True); self.compare_combo.clear(); self.compare_combo.addItems(texts); self.compare_combo.setCurrentIndex(sel); self.compare_combo.blockSignals(False)
        self._compare_options=options
        if sel==0 and self._compare_params is not None:  # the compared state left the history (cap or new frame)
            self._compare_params=None; self._cancel_compare(); self._compose_inset()
    def _compare_selected(self,index):
        self._compare_params=self._compare_options[index] if 0<=index<len(self._compare_options) else None
        self._cancel_compare(); self._ensure_compare(); self._compose_inset()
    def _compare_key(self):
        return None if self._compare_params is None else tuple(sorted(self._compare_params.items()))
    def _cancel_compare(self):
        fut=self._compare_future; self._compare_future=None; self._compare_meta=None; self._compare_cache=None
        if fut is not None: fut.cancel()
    def _compare_hold_allowed(self):
        """Not while a text or spin field has focus; not when another window is active."""
        focus=QApplication.focusWidget()
        if isinstance(focus,(QLineEdit,QAbstractSpinBox,QTextEdit,QPlainTextEdit)): return False
        active=QApplication.activeWindow(); return active is None or active is self
    def _set_compare_hold(self,on):
        on=bool(on)
        if on==self._compare_hold: return
        self._compare_hold=on; self._compose_inset()
    def _ensure_compare(self):
        """One extra render with the compare state's params on the same rect, cached until the next render request (params, pan, mask)."""
        key=self._compare_key()
        if key is None or self.frame is None or self.mask is None or self.image_shape is None or self._quiescing: return
        gen=self._render_generation
        if self._compare_cache is not None and self._compare_cache[:2]==(gen,key): return
        if self._compare_future is not None and self._compare_meta is not None and self._compare_meta[:2]==(gen,key): return  # in flight or finished and waiting for the poll
        self._cancel_compare()
        protect=max(0.0,float(self._compare_params.get(BOKEH_KEY,0.0) or 0.0))
        if protect>0 and getattr(self.frame,'bokeh',None) is None: return  # the main render waits for the bokeh map and calls this again
        names={f.name for f in fields(GainParams)}
        cparams=replace(self.params,**{k:v for k,v in self._compare_params.items() if k in names})
        rect=self._inset_rect(); token=_RenderToken(self,gen)
        future=self._region_executor.submit(self.services.region.render_region,self.frame,self.mask.copy(),cparams,rect,cancel=token,**({'bokeh_protect':protect} if protect>0 else {}))
        self._compare_future=future; self._compare_meta=(gen,key,self._frame_key)
        self._region_poll_timer.start()
    def _compose_inset(self):
        """Show the inset: split (before = Original or the compare state, after = current) or, while the compare key is held, the compare image alone."""
        last=self._inset_last
        if last is None: return
        rect,before,after=last
        key=self._compare_key(); gen=self._render_generation
        compare=self._compare_cache[2] if (key is not None and self._compare_cache is not None and self._compare_cache[:2]==(gen,key) and self._compare_cache[3]==rect) else None  # V0101B-W37-V: same rect only; a compare image of a newer pan position must not be paired with the older main image
        if self._compare_hold:
            if key is not None and compare is None: return  # keep the current view until the compare render lands
            shown,other=(before if key is None else compare),None
        else:
            shown,other=(before if (key is None or compare is None) else compare),after
        self.inset_view.set_images(shown,other,generation=gen); self.inset_view.image_origin=(rect.x,rect.y)

    def _request_render(self):
        if self.frame is not None and not self._quiescing:
            self._render_generation+=1
            self.inset_view.set_badge('busy','Updating...')
            self._render_timer.start()
    def _load_ext_params(self,frame_dir):
        """W33: a frame with neither settings_ext.json nor settings.json is NEW: it gets the app default (preferences_ext.json) and the sidecar is written now. Otherwise the sidecar, or V1 (bokeh 0.0) when absent."""
        from app.contracts import conventions
        load=getattr(self.services.frames,'load_ext_params',None)
        if load is None or not frame_dir:return V1_EXT_PARAMS
        try:
            ext=load(frame_dir)
            folder=Path(frame_dir)
            if ext==V1_EXT_PARAMS and not (folder/conventions.SETTINGS_EXT_FILE).exists() and not (folder/'settings.json').exists():
                ext=self.services.appfiles.load_ext_preferences()
                save=getattr(self.services.frames,'save_ext_params',None)
                if save is not None: save(frame_dir,ext)
            return ext
        except Exception:return V1_EXT_PARAMS
    def _sync_bokeh_controls(self):
        """W33: move the Protect bokeh slider and Show bokeh checkbox to the open frame's values (no signals)."""
        self._set_bokeh_slider(self._bokeh_protect())
        self.show_bokeh_check.blockSignals(True); self.show_bokeh_check.setChecked(bool(getattr(self.ext_params,'show_bokeh',False))); self.show_bokeh_check.blockSignals(False)
        self._update_bokeh_views()
    def _set_bokeh_slider(self,value):
        self.bokeh_slider.blockSignals(True); self.bokeh_slider.setValue(round(float(value)*1000)); self.bokeh_slider.blockSignals(False); self.bokeh_value_label.setText(f'{float(value):.2f}')
    def _apply_bokeh(self,value,save):
        """W33: store the Protect bokeh value on the open frame (sidecar when save), re-render. Preview full goes stale."""
        self.ext_params=replace(self.ext_params,bokeh_protect=min(1.0,max(0.0,float(value))))
        if save: self._save_ext_for_open_frame()
        self._mark_full_stale(); self._request_render()
    def _save_ext_for_open_frame(self):
        save=getattr(self.services.frames,'save_ext_params',None)
        if save is None or self._frame_key is None or not self._frame_key[1]:return
        try:save(self._frame_key[1],self.ext_params)
        except Exception as exc:logging.getLogger('deblur').warning('ext params not saved: %r',exc); self.statusBar().showMessage(user_message(exc),8000)
    def _show_bokeh_toggled(self,checked):
        """W33 Show bokeh map: view aid, saved in settings_ext.json (ExtParams.show_bokeh) for the open frame."""
        self.ext_params=replace(self.ext_params,show_bokeh=bool(checked))
        if self.frame is not None: self._save_ext_for_open_frame()
        self._update_bokeh_views()
    def _update_bokeh_views(self,rect=None):
        """W33: red tint of frame.bokeh on the inset crop and on the full frame; none when off or no map yet."""
        b=getattr(self.frame,'bokeh',None) if self.frame is not None else None
        if b is None or not self.show_bokeh_check.isChecked() or self.mask is None or self.image_shape is None:
            self.inset_view.set_bokeh(None); self.full_view.set_bokeh(None); return
        h,w=self.image_shape; side=1024; x=max(0,min(w-side,int(self.inset_center[0]-side/2))); y=max(0,min(h-side,int(self.inset_center[1]-side/2)))
        if rect is not None: self.inset_view.set_bokeh(b[rect.y:rect.y+rect.h,rect.x:rect.x+rect.w])  # W33-V: tint follows the rendered crop (pan/zoom)
        else: self.inset_view.set_bokeh(b[y:y+min(side,h),x:x+min(side,w)])
        before=self.full_view.before
        if before is None: self.full_view.set_bokeh(None); return
        fh,fw=before.shape[:2]
        if self._full_bokeh_src is not b or self._full_bokeh is None or self._full_bokeh.shape[:2]!=(fh,fw):  # W38: resample once per map and size, not on every inset render
            self._full_bokeh=b[np.linspace(0,b.shape[0]-1,fh).astype(int)][:,np.linspace(0,b.shape[1]-1,fw).astype(int)]; self._full_bokeh_src=b
        self.full_view.set_bokeh(self._full_bokeh)
    def _bokeh_protect(self):
        try:return max(0.0,float(getattr(self.ext_params,'bokeh_protect',0.0) or 0.0))
        except (TypeError,ValueError):return 0.0
    def set_ext_params(self,ext):
        """W30 hook for the Protect bokeh slider (W33): store the new values, mark Preview full stale, re-render the inset."""
        self.ext_params=ext; self._mark_full_stale(); self._request_render()
    def _wait_for_bokeh(self):
        """protect > 0 but the frame has no bokeh map yet: compute it in the background; the inset shows a badge and waits."""
        key=self._frame_key; frame=self.frame
        if key is None or self._bokeh_wait_for==key:return
        self._bokeh_wait_for=key; self.inset_view.set_badge('bokeh',_BOKEH_BUSY_TEXT)
        frames=self.services.frames; frame_dir=key[1]
        def work():
            try:ensure_frame_bokeh(frames,frame,frame_dir); return None
            except Exception as exc:return exc
        self._run_service_async(work,lambda error:self._bokeh_ready(key,error),holds_frame=True)
    def _bokeh_ready(self,ident,error):
        if self._bokeh_wait_for==ident:self._bokeh_wait_for=None
        if ident!=self._frame_key:return
        self.inset_view.set_badge('bokeh',None); self._update_bokeh_views()
        if error is not None:
            logging.getLogger('deblur').error('bokeh map failed: %r',error); self._show_inset_error(M.display_text(error)); return
        self._request_render()
    def _inset_in_flight(self):
        return any(f is not None and not f.done() for f in self._region_futures)
    def _inset_rect(self):
        h,w=self.image_shape; side=self._inset_side_effective(); x=max(0,min(w-side,int(self.inset_center[0]-side/2))); y=max(0,min(h-side,int(self.inset_center[1]-side/2)))
        return Rect(x,y,min(side,w),min(side,h))
    def _render_inset(self):
        if self.frame is None:
            self._inset_pending=False; return
        protect=self._bokeh_protect()
        if protect>0 and getattr(self.frame,'bokeh',None) is None:self._wait_for_bokeh(); return
        if self._inset_in_flight(): self._inset_pending=True; return  # W38: one render in flight; the newest request runs when it finishes
        self._inset_pending=False
        rect=self._inset_rect(); request_id=self._render_generation
        token=_RenderToken(self,request_id)  # W38: superseded before start -> the renderer skips it
        future=self._region_executor.submit(self.services.region.render_region,self.frame,self.mask.copy(),self.params,rect,cancel=token,**({'bokeh_protect':protect} if protect>0 else {}))
        self._region_futures[future]=(request_id,self._frame_key)
        self._region_poll_timer.start()
        self._ensure_compare()

    def _poll_region_threads(self):
        for future,(completed,failed) in tuple(self._service_futures.items()):
            if not future.done():continue
            del self._service_futures[future]
            if future.cancelled():failed(QueuedJobCancelled()); continue
            try:result=future.result()
            except Exception as exc:failed(exc)
            else:completed(result)
        for future,(generation,frame_key) in tuple(self._region_futures.items()):
            if not future.done():continue
            del self._region_futures[future]
            if future.cancelled() or frame_key!=self._frame_key:continue
            try:result=future.result()
            except OperationCancelled:pass  # W38-V: a superseded or closing render is not an error
            except Exception as exc:
                if generation==self._render_generation:self._show_inset_error(M.display_text(exc)); self.inset_view.set_badge('busy',None)
            else:
                if result is not None:self._region_completed(generation,result)  # None: superseded before start (W38)
        if self._inset_pending and self.frame is not None and not self._quiescing and not self._inset_in_flight(): self._render_inset()  # W38: latest pending request runs now
        fut=self._compare_future
        if fut is not None and fut.done():  # W37: the compare render (separate from the main inset render)
            self._compare_future=None; gen,key,frame_key=self._compare_meta; self._compare_meta=None
            if not fut.cancelled() and frame_key==self._frame_key:
                result=None
                try: result=fut.result()
                except OperationCancelled: pass
                except Exception as exc:
                    if gen==self._render_generation: self._show_inset_error(M.display_text(exc))
                if result is not None and gen==self._render_generation and key==self._compare_key():
                    self._compare_cache=(gen,key,result.after,result.rect); self._compose_inset()
        if not self._region_futures and not self._service_futures and self._compare_future is None:self._region_poll_timer.stop()

    def _run_service_async(self,work,completed,holds_frame=False):
        future=self._region_executor.submit(work)
        if holds_frame:self._export_futures=[f for f in self._export_futures if not f.done()]+[future]
        self._service_futures[future]=(completed,lambda exc:QMessageBox.warning(self,'Operation failed',user_message(exc)))
        self._region_poll_timer.start()

    def _region_completed(self,request_id,result):
        if request_id!=self._render_generation:return
        self._clear_inset_error(); self.inset_view.set_badge('busy',None)
        x,y=result.rect.x,result.rect.y; rect=result.rect
        self._pending_paint_revision=self.inset_view.paint_revision+1; self._pending_paint_generation=request_id
        self._inset_last=(rect,result.before,result.after); self._compose_inset()
        self.inset_view.set_overlay(self.mask[y:y+rect.h,x:x+rect.w],getattr(self,'overlay_colour_value','#ff3b30'),self.overlay_opacity.value()/100,self.overlay_hide.isChecked()); self._update_bokeh_views(rect)
    def _inset_painted(self,revision,generation):
        if self._slider_release is not None and self._pending_paint_revision is not None and revision>=self._pending_paint_revision and generation==self._pending_paint_generation==self._slider_release[1]:
            self.last_slider_latency_ms=self.latency.record((time.perf_counter()-self._slider_release[0])*1000); self._slider_release=None; self._pending_paint_revision=None; self._pending_paint_generation=None


    def start_processing(self,raw_path=None):
        if self._quiescing:
            self.statusBar().showMessage(M.START_BLOCKED_TEXT,8000); return
        if raw_path:self.raw_path=raw_path
        if not self.raw_path:return
        self._job_generation+=1; job_generation=self._job_generation; job_raw=self.raw_path; job_dir=self.services.frames.frame_dir_for(job_raw)
        job_owner=('job',job_generation); self._eta_s=None; self._eta=M.EtaEstimator(); self._set_busy(True,job_owner); self._refresh_pane_text(); self._started=time.monotonic(); self.progress.setValue(0); self.stage_label.setText('Starting'); self._elapsed_timer.start()
        try:
            vram=self.services.worker.check_vram()
            if not vram.ok:raise VramInsufficientError(vram.message or 'Not enough free VRAM. No CPU fallback is available.',0,0)
            frame_dir=self.services.frames.begin_processing(job_raw); job_dir=frame_dir
            face_available=Feature.FACE_MASK not in self._badge.disabled_features
            self._active_job=(job_generation,job_raw,frame_dir); self._job_params=self.params
            self.job=self.services.worker.start(job_raw,frame_dir,lambda ev:self._bridge.event.emit((job_generation,job_raw,frame_dir,ev)),face_models_available=face_available)
        except Exception as exc:
            self._elapsed_timer.stop(); self._set_busy(False,job_owner); QMessageBox.warning(self,'Cannot process frame',M.display_text(exc))
    def worker_event(self,payload):
        if isinstance(payload,tuple):job_generation,job_raw,job_dir,event=payload
        else:
            active=getattr(self,'_active_job',(self._job_generation,self.raw_path,self._frame_key[1] if self._frame_key else None))
            job_generation,job_raw,job_dir=active; event=payload
        if job_generation!=self._job_generation or job_raw!=self.raw_path:return
        if event.stage is not None:self.stage_label.setText(STAGE_LABELS.get(event.stage,status_text(event.stage)))
        self.elapsed_label.setText(f'{int(event.elapsed_s//60):02d}:{int(event.elapsed_s%60):02d}')
        if event.fraction is not None:self.progress.setValue(round(event.fraction*100))
        self._update_eta(event)
        if event.kind in ('done','error','cancelled'):
            self._elapsed_timer.stop()
            self._set_busy(False,('job',job_generation))
            if event.kind=='done':
                probe=self.services.frames.commit_processing(job_dir); self._probe=probe; self._update_frame_info(); self.open_processing_data_folder_button.setVisible(True)
                self._load_settings(self.services.frames.load_settings(job_dir))
                job_params=getattr(self,'_job_params',None); self._job_params=None
                if job_params is not None:self._set_params(job_params)
                self.set_frame(self.services.frames.load_arrays(job_dir),job_raw,job_dir)
                if job_params is not None:self._save_settings()
                self.mask=self.services.frames.load_mask(job_dir); self.services.mask.reset(self.frame.auto_mask,self.mask); self._update_overlay(); self._request_render(); self.stage_label.setText('Ready')
                self._apply_pending_state()  # W36: a state held while processing is applied after commit + defaults
            elif event.kind=='error':
                logging.getLogger('deblur').error('worker error: %s', event.message)
                QMessageBox.critical(self,'Processing failed',user_message(WorkerError(event.message,event.stage,-1)))
        self._refresh_pane_text()
    def _update_eta(self,event):
        """Whole-job ETA from measured stage weights (M.EtaEstimator); may rise, throttled, rounded."""
        self._eta_s=self.__dict__.setdefault('_eta',M.EtaEstimator()).update(event.stage,event.fraction,event.elapsed_s)
    def _refresh_pane_text(self):
        """Placeholder text of the inset and full panes by state (notes 1, 26)."""
        if not hasattr(self,'inset_view') or not hasattr(self,'full_view'): return
        name=Path(self.raw_path).name if self.raw_path else ''
        owner=getattr(self,'_busy_owner',None); probe=getattr(self,'_probe',None)
        if name and owner is not None and owner[0]=='job': text=M.opening_text(name,getattr(self,'_eta_s',None))
        elif name and probe is not None and probe.status==FrameStatus.CACHE_CLEARED: text=M.cache_cleared_text(name)
        else: text=M.NO_FRAME_TEXT
        for view in (self.inset_view,self.full_view): view.empty_text=text; view.update()
    def _set_busy(self,busy,owner=None):
        if busy:self._busy_owner=owner
        elif owner is not None and self._busy_owner!=owner:return
        else:self._busy_owner=None
        self._busy=busy
        self.progress.setRange(0,0) if busy else (self.progress.setRange(0,100),self.progress.setValue(0))  # stage fractions are per stage, so show busy while a job runs
        for c in self.adjust_controls:c.setEnabled(not busy and self._ready)
        self.cancel_button.setEnabled(busy)
        self._update_deps()
    def _tick_elapsed(self):
        elapsed=int(time.monotonic()-self._started); self.elapsed_label.setText(f'{elapsed//60:02d}:{elapsed%60:02d}')
    def cancel_job(self):
        owner=self._busy_owner
        if owner and owner[0]=='preview' and owner[1]==self._preview_generation:
            if getattr(self,'_render_cancel',None) is not None and getattr(self,'_render_thread',None) is not None and self._render_thread.isRunning():self._render_cancel.cancelled=True
        elif owner and owner[0]=='job' and owner[1]==self._job_generation and getattr(self,'job',None) is not None and not getattr(self.job,'_ui_cancelled',False):
            self.job.cancel(); self.job._ui_cancelled=True
    def _process_or_redownload(self):
        if Feature.PROCESS in getattr(self,'_badge',None).disabled_features:
            items=[s for s in self._badge.problems if Feature.PROCESS in s.item.features and s.item.source.get('kind')!='none']
            keys=[s.item.key for s in items]
            if keys and self._confirm_redownload('Redownload dependencies',items):self._run_service_async(lambda:self.services.deps.redownload(keys,progress=self._bridge.progress.emit),lambda _:self._update_deps())
        else:self.start_processing()
    def _confirm_redownload(self,title,statuses):
        lines=[f"{s.item.label} ({s.item.bytes:,} B)" if s.item.bytes is not None else f'{s.item.label} (size unknown)' for s in statuses]
        known_bytes=sum(s.item.bytes or 0 for s in statuses)
        total=f'{known_bytes:,} B total' if all(s.item.bytes is not None for s in statuses) else f'{known_bytes:,} B known total'
        message='Download these dependencies?\n\n'+'\n'.join(lines)+f'\n\n{total}'
        return _ask_destructive(self,title,message)
    def redownload_selected(self):
        badge=getattr(self,'_badge',None)
        selected={row.text().split(':',1)[0] for row in self.dependency_list.selectedItems()}
        items=[s for s in badge.problems if s.item.key in selected and s.item.source.get('kind')!='none'] if badge else []
        keys=[s.item.key for s in items]
        if keys and self._confirm_redownload('Redownload dependency',items):
            self._deps_attempted=True
            self._run_service_async(lambda:self.services.deps.redownload(keys,progress=self._bridge.progress.emit),lambda _:self._update_deps())
    def redownload_all(self):
        badge=getattr(self,'_badge',None); items=[s for s in badge.problems if s.item.source.get('kind')!='none'] if badge else []; keys=[s.item.key for s in items]
        if keys and self._confirm_redownload('Redownload dependencies',items):
            self._deps_attempted=True; self.deps_banner.download_all.setText(M.DEPS_RETRY_TEXT)
            self._run_service_async(lambda:self.services.deps.redownload(keys,progress=self._bridge.progress.emit),lambda _:self._update_deps())
    def _check_for_updates(self):
        # verifies size + SHA-256 only; never downloads. Downloads still need the confirm dialog.
        self._run_service_async(lambda:self.services.deps.check(full_hash=True),lambda statuses:self._update_deps(statuses))
    def preview_full(self):
        if self.frame is None or self._quiescing:return
        self._preview_generation+=1; generation=self._preview_generation; frame_key=self._frame_key
        if getattr(self,'_render_cancel',None) is not None and getattr(self,'_render_thread',None) is not None and self._render_thread.isRunning():self._render_cancel.cancelled=True
        self._clear_full_stale(); self.full_view.set_badge('busy','Updating...')
        owner=('preview',generation); self._set_busy(True,owner); self._started=time.monotonic(); self._elapsed_timer.start(); self._render_cancel=CancelFlag()
        previous=getattr(self,'_render_thread',None)
        if previous is not None and not previous.isRunning():previous.deleteLater()
        self._render_thread=FullRenderThread(self.services,self.frame,self.mask.copy(),self.params,self._render_cancel,generation,frame_key,self,bokeh_protect=self._bokeh_protect(),frame_dir=frame_key[1] if frame_key else None)
        self._render_thread.progress.connect(self._preview_progress); self._render_thread.completed.connect(self._preview_completed); self._render_thread.failed.connect(self._preview_failed); self._render_thread.start()
    def _preview_progress(self,payload):
        generation,frame_key,progress=payload
        if generation==self._preview_generation and frame_key==self._frame_key:self._render_progress(progress)
    def _render_progress(self,progress):
        self.stage_label.setText(progress.stage); self.elapsed_label.setText(f'{int(progress.elapsed_s//60):02d}:{int(progress.elapsed_s%60):02d}')
        if progress.fraction is not None:self.progress.setValue(round(progress.fraction*100))
    def _preview_completed(self,payload):
        generation,frame_key,result=payload
        if generation!=self._preview_generation or frame_key!=self._frame_key:return
        self.full_view.set_badge('busy',None)
        self._elapsed_timer.stop(); self.preview_latency.record((time.monotonic()-self._started)*1000); self.full_view.set_images(result.before,result.after,(0,0)); self._full_images_changed(); self._update_bokeh_views(); self.stage_label.setText('Preview full complete'); self._set_busy(False,('preview',generation))
    def _preview_failed(self,payload):
        generation,frame_key,error=payload
        if generation!=self._preview_generation or frame_key!=self._frame_key:return
        self.full_view.set_badge('busy',None)
        self._elapsed_timer.stop(); self._set_busy(False,('preview',generation))
        if 'cancel' in str(error).lower():self.stage_label.setText('Preview full cancelled')
        else:
            logging.getLogger('deblur').error('preview failed: %r', error)
            QMessageBox.critical(self,'Preview failed',user_message(error))
    def export_current(self):
        if self._quiescing:return
        if not self.raw_path or not self._ready or self.frame is None or not self._frame_key or self._frame_key[0]!=self.raw_path:return
        raw_path,frame_dir=self._frame_key
        last=self._last_export_dir; folder=Path(last) if last and os.path.isdir(last) else Path(raw_path).parent
        protect=self._bokeh_protect(); name=self.services.exporter.default_filename(Path(raw_path).stem,self.params,bokeh_protect=protect) if protect>0 else self.services.exporter.default_filename(Path(raw_path).stem,self.params); suggested=str(folder/name)
        path,_=QFileDialog.getSaveFileName(self,'Export DNG',suggested,'Digital Negative (*.dng)')
        if not path:return
        self._last_export_dir=str(Path(path).parent)
        # The save dialog already asked "replace?" for an existing file, so ask only once. Publish-time no-clobber (D1) is unchanged:
        # a file that appears after this point is still refused because overwrite stays False.
        overwrite=os.path.exists(path)
        if getattr(self,'_probe',None) is not None:
            fresh=self.services.frames.probe(raw_path); self._probe=fresh
            if fresh.status!=FrameStatus.COMPLETE:
                conflict=self._conflict_detail(fresh)
                text=user_message(FrameFolderError(conflict,fresh.frame_dir)) if conflict is not None else status_text(fresh.status)
                QMessageBox.warning(self,'Export',text); self._update_deps(); return
        frame=self.frame; mask=self.mask.copy(); params=self.params
        def export():
            kw={}
            if protect>0:ensure_frame_bokeh(self.services.frames,frame,frame_dir); kw={'bokeh_protect':protect}  # W30: wait, never skip; same helper as the preview
            gain=self.services.gain.gain_map(frame,mask,params,**kw)
            return self.services.exporter.export_dng(raw_path,gain,path,overwrite=overwrite,progress=self._bridge.progress.emit)
        self._run_service_async(export,lambda result:QMessageBox.information(self,'Export complete',M.export_saved(result.path)),holds_frame=True)
    def undo(self):
        patch=self.services.history.undo()
        if patch is not None:
            rect=self.services.mask.apply_patch(patch,'undo'); self._faces_history(patch,'undo'); self._persist_mask_change(rect)
    def redo(self):
        patch=self.services.history.redo()
        if patch is not None:
            rect=self.services.mask.apply_patch(patch,'redo'); self._faces_history(patch,'redo'); self._persist_mask_change(rect)
    # ----- W34 Faces panel (S4/S5): controller in wp_ui/faces_panel.py; face jobs through the worker's FaceJobWorker API
    def _faces_build(self):
        self.faces_panel=FacesPanel(); self._faces_ctl=None; self._faces_ext_key=None; self._faces_busy=False
        self._faces_pending=None; self._faces_adding=False; self._faces_job=None; self._ask_detect=_ask_detect_mode
        self._faces_bridge=FacesBridge(self); self._faces_bridge.event.connect(self._faces_event)
        self.faces_panel.toggled.connect(self._faces_toggle)
        self.faces_panel.add_requested.connect(lambda:self._faces_set_add_mode(True))
        self.faces_panel.detect_requested.connect(self._faces_detect)
        self.faces_panel.settings_changed.connect(self._faces_settings_changed)
        self.inset_view.face_clicked.connect(self._faces_clicked)
        self._faces_esc=QAction(self); self._faces_esc.setShortcut(QKeySequence('Esc')); self._faces_esc.triggered.connect(self._faces_cancel_add); self.addAction(self._faces_esc)
        self._sync_faces()
    def _faces_ctl_for(self):
        """Controller for the open frame (rebuilt when the frame changes); None when no frame or mask is open."""
        if self.frame is None or self._frame_key is None or self.mask is None: return None
        if not all(hasattr(self.services.frames,n) for n in ('load_faces','save_faces','load_face_crop')): return None  # stores without the W25 face API
        frame_dir=self._frame_key[1]
        if self._faces_ctl is None or self._faces_ext_key!=frame_dir:
            from app.wp_ui.faces_panel import FacesController
            self._faces_ctl=FacesController(self.services,self.services.frames,frame_dir,self._faces_rewrite,lambda:self._persist_mask_change(None))
            self._faces_ext_key=frame_dir
        return self._faces_ctl
    def _faces_rewrite(self,infos):
        from app.wp_worker import facejobs
        frame_dir=self._frame_key[1]; facejobs.save_auto_mask(frame_dir,facejobs.union_enabled(frame_dir,self.mask.shape,infos))
    def _faces_history(self,patch,direction):
        ctl=self._faces_ctl
        if ctl is not None and ctl.on_history(patch,direction): self._sync_faces()
    def _sync_faces(self):
        ctl=self._faces_ctl_for()
        if ctl is None:
            self._faces_ctl=None; self._faces_ext_key=None
            self.faces_panel.setEnabled(False); self.faces_panel.set_faces([]); self.faces_panel.set_readout(M.FACES_NO_FRAME_TEXT)
            self.inset_view.set_face_boxes([]); self.full_view.set_face_boxes([]); return
        self.faces_panel.setEnabled(True)
        infos=ctl.faces(); self.faces_panel.set_faces(infos); self.faces_panel.set_readout(ctl.readout())
        ext=getattr(self,'ext_params',None)
        if ext is not None: self.faces_panel.set_settings(ext.face_detect)
        boxes=[(f.box,f.enabled) for f in infos]; self.inset_view.set_face_boxes(boxes); self.full_view.set_face_boxes(boxes)
        self.faces_panel.set_detect_available(os.path.isfile(os.path.join(ctl.frame_dir,'misc.npy')))
        self.faces_panel.set_busy(self._faces_busy)
    def _mask_changed_from_faces(self):
        self.mask=self.services.mask.mask; self._mark_full_stale(); self._update_overlay(); self._request_render(); self._sync_faces()
    def _faces_settings_changed(self,p):
        if self._frame_key is None or getattr(self,'ext_params',None) is None: return
        self.ext_params=replace(self.ext_params,face_detect=p)
        save=getattr(self.services.frames,'save_ext_params',None)
        if save is not None:
            try: save(self._frame_key[1],self.ext_params)
            except Exception as exc: QMessageBox.warning(self,'Faces',user_message(exc))
    def _faces_toggle(self,index,on):
        ctl=self._faces_ctl_for()
        if ctl is None or self._faces_busy: self._sync_faces(); return
        try: ctl.toggle(index,on)
        except Exception as exc: QMessageBox.warning(self,'Faces',user_message(exc))
        self._mask_changed_from_faces()
    def _faces_set_add_mode(self,on):
        if on and (self._faces_ctl_for() is None or self._faces_busy): return
        self._faces_adding=bool(on); self.inset_view.set_add_mode(on)
        self.statusBar().showMessage(M.FACES_ADD_HINT if on else '', 0 if on else 1)
    def _faces_cancel_add(self):
        if self._faces_adding:
            self._faces_set_add_mode(False); self.statusBar().showMessage(M.FACES_ADD_CANCELLED, 4000)
    def _faces_clicked(self,x,y):
        if not self._faces_adding: return
        self._faces_set_add_mode(False)
        self._faces_start('add',x=x,y=y)
    def _faces_detect(self):
        ctl=self._faces_ctl_for()
        if ctl is None or self._faces_busy: return
        if not os.path.isfile(os.path.join(ctl.frame_dir,'misc.npy')):
            QMessageBox.information(self,'Faces',M.FACES_NO_MISC_TEXT); self._sync_faces(); return
        mode=self._ask_detect(self)
        if mode is None: return
        self._faces_start('detect',params=self.faces_panel.settings(),replace=(mode=='replace'))
    def _faces_start(self,kind,**kw):
        ctl=self._faces_ctl_for()
        if ctl is None: return
        if self._faces_busy:
            QMessageBox.information(self,'Faces',M.FACES_BUSY_TEXT); return
        self._faces_pending=dict(kind=kind,old=ctl.faces(),shape=tuple(self.mask.shape),**kw)
        self._faces_busy=True; self.faces_panel.set_busy(True)
        on_event=lambda ev:self._faces_bridge.event.emit(ev)
        try:
            if kind=='add': self._faces_job=self.services.worker.add_face(ctl.frame_dir,kw['x'],kw['y'],on_event)
            else: self._faces_job=self.services.worker.detect_faces(ctl.frame_dir,kw['params'],kw['replace'],on_event)
        except Exception as exc:
            self._faces_end(); QMessageBox.warning(self,'Faces',user_message(exc)); self._sync_faces()
    def _faces_end(self):
        self._faces_pending=None; self._faces_busy=False; self._faces_job=None; self.faces_panel.set_busy(False)
    def _faces_event(self,ev):
        pend=self._faces_pending
        if pend is None: return
        kind=getattr(ev,'kind','')
        if kind=='progress': return
        if kind!='done':
            self._faces_end(); reason=getattr(ev,'message','') or ''; QMessageBox.warning(self,'Faces',M.FACES_JOB_FAILED_TEXT+(f'\n\nReason: {reason}' if reason else '')); self._sync_faces(); return
        ctl=self._faces_ctl_for(); self._faces_end()
        try:
            if ctl is None: raise RuntimeError(M.FACES_NO_FRAME_TEXT)
            if pend['kind']=='add':
                old_max=max([f.index for f in pend['old']],default=-1)
                new=[f for f in ctl.faces() if f.index>old_max]
                if new: ctl.adopt_added(max(f.index for f in new))
            else:
                new_union=None
                if pend['replace']:
                    new_union=np.load(os.path.join(ctl.frame_dir,'auto_mask.npy'),allow_pickle=False).astype(np.float32)
                ctl.adopt_detect(pend['old'],replace_mask=pend['replace'],shape=pend['shape'],new_union=new_union)
        except Exception as exc:
            QMessageBox.warning(self,'Faces',user_message(exc))
        self._mask_changed_from_faces()
    def _persist_mask_change(self,rect):
        if self.raw_path and self._frame_key:self.services.frames.save_mask(self._frame_key[1],self.services.mask.mask)
        self.mask=self.services.mask.mask; self._mark_full_stale(); self._update_overlay(); self._request_render()
    def all_widget_texts(self):return [w.text() for w in self.findChildren(QLabel)+self.findChildren(QPushButton)+self.findChildren(QCheckBox)]
    def _choose_overlay_colour(self):
        color=QColorDialog.getColor(QColor('#ff3b30'),self,'Overlay colour')
        if color.isValid():self.overlay_colour_value=color.name(); self.overlay_colour.setStyleSheet(f'background:{color.name()}'); self._update_overlay(); self._overlay_prefs_changed()
    def _inset_side_effective(self):
        """Inset side in image px: the chosen value, clamped to 256..2048 and to the image's short side (W21)."""
        h,w=self.image_shape; return max(1,min(self.inset_side_px,INSET_SIDE_MAX_PX,h,w))
    def _inset_side_from_combo(self):
        try: px=int(self.inset_side_combo.currentText())
        except ValueError: px=self.inset_side_px
        self._set_inset_side(px)
    def _set_inset_side(self,px,save=True):
        px=max(INSET_SIDE_MIN_PX,min(int(px),INSET_SIDE_MAX_PX)); self.inset_side_px=px
        self.navigator.set_inset_side(px); self.inset_side_combo.setCurrentText(str(px))
        if self.frame is not None and self.image_shape is not None: self._request_render(); self._update_overlay()
        if save: self._save_inset_side()
    def _save_inset_side(self):
        """W21: the inset area lives in settings_ext.json (W25 data), never in the v1 viewport block.
        Read, replace this one field, write back, so the other ext fields (bokeh, faces) are kept."""
        if not self.raw_path or not self._ready: return
        frames=self.services.frames; frame_dir=frames.frame_dir_for(self.raw_path)
        try: frames.save_ext_params(frame_dir,replace(frames.load_ext_params(frame_dir),inset_side_px=self.inset_side_px))
        except Exception as exc: logging.getLogger('deblur').warning('inset area not saved: %r',exc); self.statusBar().showMessage('Inset area not saved',8000)
    def _inset_mask_crop(self):
        """Mask pixels under the inset view (same window as the overlay)."""
        h,w=self.image_shape; side=self._inset_side_effective(); x=max(0,min(w-side,int(self.inset_center[0]-side/2))); y=max(0,min(h-side,int(self.inset_center[1]-side/2)))
        return self.mask[y:y+min(side,h),x:x+min(side,w)]
    def _update_overlay(self):
        if self.mask is not None and self.image_shape is not None:
            self.inset_view.set_overlay(self._inset_mask_crop(),getattr(self,'overlay_colour_value','#ff3b30'),self.overlay_opacity.value()/100,self.overlay_hide.isChecked())
        self._update_mask_view()
    def _update_mask_view(self):
        """W28 / S13: black-and-white mask on both views while the checkbox is on; off restores the normal views."""
        on=self.mask_view_check.isChecked() and self.mask is not None and self.image_shape is not None
        if not on:
            for view in (self.inset_view,self.full_view): view.set_mask_view(None); view.set_badge('mask_view',None)
            return
        self.inset_view.set_mask_view(self._inset_mask_crop()); self.full_view.set_mask_view(self.mask)
        for view in (self.inset_view,self.full_view): view.set_badge('mask_view',M.MASK_VIEW_BADGE)
    def _mask_view_changed(self,_checked=False):
        self._update_mask_view()
    def _sync_brush_ring(self):
        self.inset_view.set_brush_ring(self.brush_size.value(),self.brush_feather.value())
    def _apply_brush_stroke(self,points):
        if not self.brush_edit.isChecked() or self.mask is None:return
        from app.contracts.params import BrushStroke
        settings=BrushSettings(self.brush_size.value(),self.brush_feather.value(),self.brush_opacity.value(),self.gray_value.value())
        patch=self.services.mask.apply_stroke(BrushStroke(tuple(points),self.brush_mode,settings))
        if patch is not None:
            self.services.history.push(patch)
            self._persist_mask_change(getattr(patch,'rect',None)); self._save_settings()
    def _export_in_flight(self):
        self._export_futures=[f for f in self._export_futures if not f.done()]
        return bool(self._export_futures)
    def _processing_dir(self):
        """Frame folder an active processing job is writing, else None."""
        owner=self._busy_owner
        if not (owner and owner[0]=='job' and owner[1]==self._job_generation):return None
        active=getattr(self,'_active_job',None)
        if active and active[0]==self._job_generation:return active[2]
        return self.services.frames.frame_dir_for(self.raw_path) if self.raw_path else None
    def _clear_refusal(self,frame_dir=None):
        """Plain reason a clear must not start now (None if allowed). frame_dir None = any frame."""
        if self._export_in_flight():return _EXPORT_TEXT
        busy_dir=self._processing_dir()
        if busy_dir is not None and (frame_dir is None or busy_dir==frame_dir):return _PROCESSING_TEXT
        return None
    def _quiesce(self,timeout):
        """Stop admitting work, cancel cooperatively and wait (bounded, Qt loop running) until preview, region and service work has exited."""
        if self._quiescing:return False
        self._quiescing=True
        try:
            self._inset_pending=False; self._render_timer.stop(); self.inset_view.set_badge('busy',None); self.full_view.set_badge('busy',None)
            thread=getattr(self,'_render_thread',None); flag=getattr(self,'_render_cancel',None)
            if flag is not None and thread is not None and thread.isRunning():flag.cancelled=True
            for f in (*self._region_futures,*self._service_futures,*((self._compare_future,) if self._compare_future is not None else ())):f.cancel()
            deadline=time.monotonic()+timeout
            while True:
                self._poll_region_threads()
                if not self._region_futures and not self._service_futures and self._compare_future is None and not (thread is not None and thread.isRunning()):return True
                if time.monotonic()>=deadline:return False
                QApplication.processEvents(); time.sleep(.01)
        finally:self._quiescing=False
    def _release_frame_refs(self):
        """Quiesce, then drop every frame/mask/image/thread reference. False (state untouched) if work did not exit in time."""
        self._history_flush()
        if not self._quiesce(_QUIESCE_TIMEOUT_S):return False
        self.mask_view_check.setChecked(False)  # W28: session-only view, cleared when the frame is released
        old_preview=('preview',self._preview_generation)
        if self._busy_owner==old_preview:self._elapsed_timer.stop(); self._set_busy(False,old_preview)
        self._preview_generation+=1; self._render_generation+=1; self._render_timer.stop()
        thread=getattr(self,'_render_thread',None)
        if thread is not None:thread.frame=None; thread.mask=None
        self._render_thread=None; self._render_cancel=None
        self.frame=None; self.image_shape=None; self._frame_key=None; self._ready=False; self.mask=None; self._sync_faces()
        self._region_futures.clear(); self._service_futures.clear(); self._cancel_compare(); self._inset_last=None; self.services.history.clear(); self.services.mask.reset(np.zeros((1,1),np.float32))
        self.navigator.set_view(np.zeros((1,1,3),np.float32)); self.inset_view.set_images(None); self.inset_view.set_overlay(None,'#ff3b30',.35,False); self.inset_view.set_bokeh(None); self.full_view.set_bokeh(None); self.full_view.set_images(None); self._full_images_changed()
        self.export_button.setEnabled(False); gc.collect()
        return True
    def _after_clear(self):
        self.open_processing_data_folder_button.setVisible(False); self.export_button.setEnabled(False)
        if self.raw_path:
            try:self._probe=self.services.frames.probe(self.raw_path)
            except Exception:self._probe=None
        self._update_frame_info(); self._update_deps(); self._refresh_pane_text()
    def clear_cache(self):
        if not self.raw_path:return
        frame_dir=self.services.frames.frame_dir_for(self.raw_path)
        try:probe=self.services.frames.probe(self.raw_path)
        except Exception as exc:QMessageBox.warning(self,'Clear cache',user_message(exc)); return
        if probe.status not in _CLEARABLE:
            conflict=self._conflict_detail(probe)
            QMessageBox.warning(self,'Clear cache',user_message(FrameFolderError(conflict,frame_dir)) if conflict is not None else (_NO_CACHE_TEXT if probe.status==FrameStatus.NEW else status_text(probe.status))); return
        refusal=self._clear_refusal(frame_dir)
        if refusal:QMessageBox.warning(self,'Clear cache',refusal); return
        n=self.services.frames.model_output_bytes(frame_dir)
        if not _ask_destructive(self,'Clear cache',f'Clear model cache ({M.human_size(n)})?'):return
        refusal=self._clear_refusal(frame_dir)
        if refusal:QMessageBox.warning(self,'Clear cache',refusal); return
        if not self._release_frame_refs():QMessageBox.warning(self,'Clear cache',_BUSY_TEXT); return
        message=None
        try:
            freed=self.services.frames.clear_model_outputs(frame_dir)
            logging.getLogger('deblur').info('clear cache: frames=1 bytes_freed=%d dir=%s',freed,frame_dir)
        except Exception as exc:
            message=user_message(exc)+_CLOSED_SUFFIX
            logging.getLogger('deblur').warning('clear cache failed: frames=0 dir=%s error=%r',frame_dir,exc)
        self._after_clear()
        if message:QMessageBox.warning(self,'Clear cache',message)
    def clear_all(self):
        if self._export_in_flight():QMessageBox.warning(self,'Clear all',_EXPORT_TEXT); return
        n=self.services.appfiles.total_registered_bytes()
        if not _ask_destructive(self,'Clear all',f'Clear model outputs ({M.human_size(n)})?'):return
        if self._export_in_flight():QMessageBox.warning(self,'Clear all',_EXPORT_TEXT); return
        entries=[e for e in self.services.appfiles.entries() if not e.missing]
        active_dir=(self._frame_key[1] if self._frame_key else (self.services.frames.frame_dir_for(self.raw_path) if self.raw_path else None))
        released=False
        if active_dir is not None and self._processing_dir()!=active_dir and any(e.frame_dir==active_dir for e in entries):
            if not self._release_frame_refs():QMessageBox.warning(self,'Clear all',_BUSY_TEXT); return
            released=True
        busy_dir=self._processing_dir(); problems=[]; cleared=0; freed_total=0
        for e in entries:
            if busy_dir is not None and e.frame_dir==busy_dir:problems.append(_PROCESSING_TEXT); continue
            try:
                freed_total+=self.services.frames.clear_model_outputs(e.frame_dir); cleared+=1
            except Exception as exc:problems.append(user_message(exc))
        logging.getLogger('deblur').info('clear all: frames=%d bytes_freed=%d failed=%d',cleared,freed_total,len(problems))
        if released:self._after_clear()
        if problems:QMessageBox.warning(self,'Clear all',M.clear_some_failed(problems,released))
    def _set_params(self,params):
        """Make params the open frame's adjustments and move the sliders to match (signals blocked, nothing saved here)."""
        self.params=params
        for key,slider in self.sliders.items():
            slider.blockSignals(True); slider.setValue(round(getattr(params,key)*1000)); slider.blockSignals(False); self._refresh_value(key)
    def _apply_new_frame_defaults(self):
        """D6: a NEW frame starts from the app's default_params. Frames with saved data keep their own settings."""
        try:defaults=self.services.appfiles.load_preferences().default_params
        except Exception as exc:logging.getLogger('deblur').warning('preferences unreadable: %r', exc); return
        self._set_params(defaults)
    def _apply_preferences(self,prefs=None,include_params=True):
        """Apply app-wide preferences to the live controls; open-frame adjustments only when include_params."""
        if prefs is None:
            try:prefs=self.services.appfiles.load_preferences()
            except Exception as exc:logging.getLogger('deblur').warning('preferences unreadable: %r', exc); self.statusBar().showMessage(M.PREFERENCES_UNREADABLE_TEXT,8000); return
        self._loading_prefs=True
        try:
            self.overlay_opacity.setValue(round(prefs.overlay_opacity*100)); self.overlay_hide.setChecked(not prefs.overlay_visible)
            self.overlay_colour_value=prefs.overlay_colour; self.overlay_colour.setStyleSheet('' if prefs.overlay_colour.lower()=='#ff3b30' else f'background:{prefs.overlay_colour}')
            for key,shown in (('navigator',prefs.show_navigator),('inset',prefs.show_inset),('full',prefs.show_full)):self.show_checks[key].setChecked(shown)
            self.link_pan_check.setChecked(prefs.link_pan_zoom)
        finally: self._loading_prefs=False
        if include_params:self._set_params(prefs.default_params)
        self._update_overlay(); self._request_render()
    def _overlay_prefs_changed(self):
        """W16A: a user change to overlay settings; written after PREFS_SAVE_DELAY_MS of quiet (restarts on each change)."""
        if self._loading_prefs: return
        self._prefs_dirty=True; self._prefs_timer.start()
    def flush_preferences(self):
        """W16A: write pending overlay changes now (debounce timer, window close). No-op when nothing changed."""
        self._prefs_timer.stop()
        if not self._prefs_dirty: return
        try:
            prefs=replace(self.services.appfiles.load_preferences(),overlay_colour=getattr(self,'overlay_colour_value','#FF3B30'),
                          overlay_opacity=self.overlay_opacity.value()/100,overlay_visible=not self.overlay_hide.isChecked(),
                          show_navigator=self.show_checks['navigator'].isChecked(),show_inset=self.show_checks['inset'].isChecked(),
                          show_full=self.show_checks['full'].isChecked(),link_pan_zoom=self.link_pan_check.isChecked())
            self.services.appfiles.save_preferences(prefs)
        except Exception as exc:
            logging.getLogger('deblur').warning('preferences not saved: %r', exc); self.statusBar().showMessage('Preferences not saved: '+user_message(exc),8000); return
        self._prefs_dirty=False
    def reset_preferences(self):
        if _ask_reset(self,M.RESET_PREFS_TITLE,M.RESET_PREFS_TEXT,M.RESET_PREFS_OK):
            try:prefs=self.services.appfiles.reset_preferences()
            except Exception as exc:
                logging.getLogger('deblur').warning('reset preferences failed: frames=0 bytes_freed=0 error=%r',exc)
                QMessageBox.warning(self,'Reset preferences',user_message(exc)); return
            logging.getLogger('deblur').info('reset preferences: frames=0 bytes_freed=0 (preferences.json only)')
            self._prefs_timer.stop(); self._prefs_dirty=False  # reset wrote defaults; a pending overlay write must not overwrite them
            self._apply_preferences(prefs,include_params=self.frame is None)
    def open_processing_folder(self):
        if self.raw_path:os.startfile(self.services.frames.frame_dir_for(self.raw_path))
    def reset_mask_tools(self):
        """W16B: overlay and brush settings back to defaults. Saved default_params and the mask are untouched."""
        if not _ask_reset(self,M.RESET_MASK_TITLE,M.RESET_MASK_TEXT,M.RESET_MASK_OK): return
        self.overlay_opacity.setValue(35); self.overlay_hide.setChecked(False)
        self.overlay_colour_value='#FF3B30'; self.overlay_colour.setStyleSheet('')
        self._update_overlay(); self._overlay_prefs_changed()
        self.brush_mode_combo.setCurrentIndex(0); self.brush_size.setValue(100); self.brush_feather.setValue(48)
        self.brush_opacity.setValue(1); self.gray_value.setValue(.5)
    def open_app_folder(self):os.startfile(self.services.appfiles.app_dir())
    def open_install_folder(self):
        """W16B: folder that holds the launcher run_deblur.cmd (this app folder)."""
        os.startfile(str(Path(__file__).resolve().parents[1]))
