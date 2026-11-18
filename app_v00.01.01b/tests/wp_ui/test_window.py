from __future__ import annotations

import os
import threading
import time
from threading import Event
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

import pytest
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.worker import Stage
from app.contracts.frames import FrameStatus
from app.contracts.params import Rect
from app.tests.wp_ui.fakes import FakeArrays, event, services
from app.wp_ui.window import MainWindow


def wait_until(app, condition, timeout=15.0):
    """W22A: event-driven wait. Pumps the Qt event loop until condition() holds; no fixed sleeps."""
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > end: raise AssertionError('timed out waiting for condition')
        app.processEvents(); QTest.qWait(5)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app, **kwargs):
    w=MainWindow(services(**kwargs)); w.resize(1100,760); w.show(); app.processEvents(); return w


def test_show_checkboxes_hide_docks_and_center_area_fills(app):
    """W13 layout: left column = Frame, navigator, controls; inset and full frame share the centre splitter."""
    w=window(app)
    try:
        panes={**w.viewport_docks,'controls':w.controls_scroll}
        before={k:d.geometry() for k,d in panes.items()}
        for name, dock in w.viewport_docks.items():
            cb=w.show_checks[name]; cb.setChecked(False); app.processEvents()
            assert not dock.isVisible()
            recipient={'navigator':'controls','inset':'full','full':'inset'}[name]
            old=before[recipient]; new=panes[recipient].geometry()
            assert (new.height()>old.height() if name=='navigator' else new.width()>old.width())
            cb.setChecked(True); app.processEvents(); assert dock.isVisible()
    finally: w.close()


def test_linked_pan_default_and_toggle(app):
    w=window(app)
    try:
        assert w.link_pan_check.isChecked()
        w.set_frame(FakeArrays((600,400))); w.inset_center=(200.0,300.0)
        w.inset_view.set_center((210.0,320.0)); app.processEvents()
        assert w.full_view.center == pytest.approx((210.0,320.0),abs=1)
        w.link_pan_check.setChecked(False); w.inset_view.set_center((220.0,330.0)); app.processEvents()
        assert w.full_view.center == pytest.approx((210.0,320.0),abs=1)
    finally: w.close()


@pytest.mark.parametrize('shape',[(600,400),(400,600)])
def test_navigator_click_maps_center_upright(app,shape):
    w=window(app)
    try:
        w.set_frame(FakeArrays(shape))
        nav=w.navigator
        assert nav.image_aspect == pytest.approx(shape[1]/shape[0],rel=.01)
        bounds=nav._bounds()
        assert bounds.width()/bounds.height()==pytest.approx(shape[1]/shape[0],rel=.01)
        nav.move_to_image_point((shape[1]*.25,shape[0]*.75))
        assert w.inset_center==pytest.approx((shape[1]*.25,shape[0]*.75),abs=1)
    finally: w.close()


def test_processing_disables_controls_updates_stage_timer_and_cancel(app):
    w=window(app)
    try:
        w.start_processing('sample.rw2')
        assert all(not c.isEnabled() for c in w.adjust_controls)
        QTest.qWait(1500)
        assert w.elapsed_label.text()!='00:00'
        w.worker_event(event(Stage.MLWNET,2.0))
        assert w.stage_label.text()=='MLWNet'
        assert w.elapsed_label.text()=='00:02'
        w.cancel_button.click(); assert w.services.worker.handle.cancels==1
    finally: w.close()


def test_missing_process_shows_redownload_and_confirmation(app,monkeypatch):
    w=window(app,missing_process=True)
    seen={}
    monkeypatch.setattr(QMessageBox,'question',lambda *a,**k: (seen.update(title=a[1],message=a[2]) or QMessageBox.StandardButton.Yes))
    try:
        assert w.process_button.text()=='Redownload dependencies' and w.process_button.isEnabled()
        assert w.warning_badge.isVisible()
        w.dependency_list.item(0).setSelected(True)
        w.redownload_selected()
        QTest.qWait(100); app.processEvents()
        assert w.services.deps.redownload_calls==[['mlwnet']]
        assert 'MLWNet' in seen['message'] and '10 B' in seen['message']
    finally: w.close()


def test_export_prefills_raw_folder_and_existing_file_asks_only_in_picker(app,monkeypatch,tmp_path):
    monkeypatch.setenv('DEBLUR_FRAME_ROOT',str(tmp_path/'frames'))  # W48: restored after the test; a direct os.environ write leaked into later tests in the same xdist worker
    monkeypatch.setenv('DEBLUR_APP_DIR',str(tmp_path/'app'))
    w=window(app)
    raw=tmp_path/'frame.rw2'; raw.write_bytes(b'')
    dest=tmp_path/'frame_hybrid_v4_a1_f1.dng'; dest.write_bytes(b'exists')
    seen={}
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getSaveFileName',lambda *a,**k:(seen.update(caption=a[1],directory=a[2]) or (str(dest),'')))
    monkeypatch.setattr(QMessageBox,'question',lambda *a,**k: pytest.fail('app must not ask a second overwrite question'))
    monkeypatch.setattr(QMessageBox,'information',lambda *a,**k: None)
    try:
        frame_dir=str(tmp_path/'frames'/'frame_deblur')
        w.raw_path=str(raw); w.set_frame(FakeArrays(),str(raw),frame_dir); w.export_current()
        assert seen['directory']==str(tmp_path/'frame_hybrid_v4_a1_f1.dng')  # FIX-H4 GN-3: the RAW's folder, not the cache folder
        for _ in range(100):
            app.processEvents(); time.sleep(.02)
            if w.services.exporter.calls and not w._service_futures: break  # let the completion dialog fire while patched
        assert [c[2] for c in w.services.exporter.calls]==[True]  # FIX-H4 GN-2: the picker already confirmed
    finally: w.close()


def test_undo_redo_shortcuts_no_step_count(app):
    w=window(app)
    try:
        w.undo_action.trigger(); w.redo_action.trigger()
        assert [c[0] for c in w.services.history.calls]==['undo','redo']
        assert not any('step' in x.lower() and any(ch.isdigit() for ch in x) for x in w.all_widget_texts())
    finally: w.close()


def test_opening_new_raw_invalidates_frame_and_history(app,monkeypatch):
    w=window(app); w.set_frame(FakeArrays(),'old.rw2','old_frame')
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName',lambda *a,**k:('new.rw2',''))
    try:
        assert w.export_button.isEnabled()
        w.open_raw()
        assert w.frame is None and w._frame_key is None and not w.export_button.isEnabled()
        assert ('clear',) in w.services.history.calls
    finally: w.close()


def test_open_complete_frame_uses_saved_mask_not_auto_mask(app,monkeypatch):
    w=window(app); w.services.frames.status=FrameStatus.COMPLETE
    w.services.frames.frame_dirs['saved.rw2']='saved_frame'
    w.services.frames.arrays_by_dir['saved_frame']=FakeArrays(auto_mask_value=.10)
    w.services.frames.masks_by_dir['saved_frame']=np.full((600,400),.85,dtype='float32')
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName',lambda *a,**k:('saved.rw2',''))
    try:
        w.open_raw()
        assert w.mask[0,0]==pytest.approx(.85)
        assert w.services.mask.mask[0,0]==pytest.approx(.85)
    finally: w.close()


def test_late_job_completion_cannot_commit_new_raw(app,monkeypatch):
    w=window(app); w.start_processing('old.rw2'); callback=w.services.worker.last_callback
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName',lambda *a,**k:('new.rw2',''))
    try:
        w.open_raw(); callback(event(Stage.MLWNET,kind='done')); app.processEvents()
        assert w.services.frames.commits==[] and w.frame is None
    finally: w.close()


def test_brush_toggle_and_history_persist_and_repaint(app):
    w=window(app); w.set_frame(FakeArrays(),'frame.rw2','frame_data')
    patch=type('Patch',(),{'rect':type('Rect',(),{'x':0,'y':0,'w':2,'h':2})()})()
    try:
        w.brush_edit.setChecked(True); assert w.inset_view.brush_enabled
        w.services.history.undo_patch=patch; generation=w._render_generation; w.undo()
        assert w.services.mask.patch_calls==['undo']
        assert w.services.frames.saved[-1][0:2]==('mask','frame_data')
        assert w._render_generation>generation
    finally: w.close()


def test_clear_cache_invalidates_export_frame(app,monkeypatch):
    w=window(app); w.raw_path='frame.rw2'; w.set_frame(FakeArrays(),'frame.rw2','frame_data')
    w.services.frames.frame_dirs['frame.rw2']='frame_data'; w.services.frames.status=FrameStatus.COMPLETE
    monkeypatch.setattr(QMessageBox,'question',lambda *a,**k: QMessageBox.StandardButton.Yes)
    try:
        w.clear_cache()
        assert w.frame is None and w._frame_key is None and not w.export_button.isEnabled()
    finally: w.close()


def test_brush_checkbox_remains_active_after_cache_reprocess(app,monkeypatch):
    w=window(app); w.set_frame(FakeArrays(),'frame.rw2','frame_data')
    w.services.frames.frame_dirs['frame.rw2']='frame_data'; w.services.frames.status=FrameStatus.COMPLETE
    monkeypatch.setattr(QMessageBox,'question',lambda *a,**k: QMessageBox.StandardButton.Yes)
    try:
        w.brush_edit.setChecked(True); w.clear_cache()
        assert w.brush_edit.isChecked() and w.inset_view.brush_enabled
        w.start_processing(); w.services.worker.last_callback(event(Stage.MLWNET,kind='done'))
        assert w.brush_edit.isChecked() and w.inset_view.brush_enabled
        wait_until(app, lambda: w.inset_view.before is not None)  # the click is ignored until the inset has painted once
        QTest.mouseClick(w.inset_view,Qt.MouseButton.LeftButton,pos=QPoint(20,20))
        assert w.services.mask.patches
    finally: w.close()


def test_clear_all_invalidates_active_frame_and_export(app,monkeypatch):
    w=window(app); w.set_frame(FakeArrays(),'frame.rw2','frame_data')
    w.services.appfiles.registered=[SimpleNamespace(missing=False,frame_dir='frame_data')]
    monkeypatch.setattr(QMessageBox,'question',lambda *a,**k: QMessageBox.StandardButton.Yes)
    try:
        w.clear_all()
        assert w.services.frames.cleared_dirs==['frame_data']
        assert w.frame is None and not w.export_button.isEnabled()
    finally: w.close()


def test_clear_all_releases_busy_owner_when_full_preview_finishes_late(app,monkeypatch):
    w=window(app); gate=Event(); w.services.region.full_gate=gate
    w.set_frame(FakeArrays(),'frame.rw2','frame_data')
    w.services.appfiles.registered=[SimpleNamespace(missing=False,frame_dir='frame_data')]
    monkeypatch.setattr(QMessageBox,'question',lambda *a,**k: QMessageBox.StandardButton.Yes)
    try:
        w.preview_full(); assert w.services.region.full_started.wait(1) and w._busy
        threading.Timer(.2,gate.set).start()  # H-UI2: clear waits for the preview thread to exit before releasing
        w.clear_all()
        assert w.frame is None and not w.export_button.isEnabled()
        assert not w._busy and not w.cancel_button.isEnabled() and not w._elapsed_timer.isActive() and w.process_button.isEnabled()
        w.start_processing(); assert w._busy and w._elapsed_timer.isActive()
        job=w.services.worker.handle; w.cancel_job()
        assert job.cancels==1 and w._busy_owner==('job',w._job_generation)
        gate.set(); QTest.qWait(100); app.processEvents()
        assert job.cancels==1 and w._busy and w._elapsed_timer.isActive()
        w.services.worker.last_callback(event(Stage.MLWNET,kind='cancelled'))
        assert not w._busy and not w._elapsed_timer.isActive()
    finally: gate.set(); w.close()


def test_brush_click_before_first_inset_paint_is_ignored(app):
    w=window(app); w.set_frame(FakeArrays(),'frame.rw2','frame_data'); w.brush_edit.setChecked(True)
    try:
        assert w.inset_view.before is None
        QTest.mouseClick(w.inset_view,Qt.MouseButton.LeftButton,pos=QPoint(20,20))
        assert w.services.mask.patches==[]
    finally: w.close()


def test_export_gain_and_dng_run_off_ui_thread_for_bound_frame(app,monkeypatch,tmp_path):
    w=window(app); frame=FakeArrays(); w.set_frame(frame,'frame.rw2','frame_data')
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getSaveFileName',lambda *a,**k:(str(tmp_path/'out.dng'),''))
    monkeypatch.setattr(QMessageBox,'information',lambda *a,**k: None)
    try:
        w.export_current(); QTest.qWait(100); app.processEvents()
        assert len(w.services.exporter.calls)==1
        assert w.services.exporter.calls[0][0]=='frame.rw2'
        assert w.services.gain.frames==[frame]
        assert w.services.gain.thread_ids[0]!=threading.get_ident()
    finally: w.close()


def test_slider_debounce_and_latency_measurement(app):
    w=window(app)
    try:
        w.set_frame(FakeArrays())
        wait_until(app, lambda: w.inset_view.before is not None and not w._render_timer.isActive())  # initial render settled
        before=len(w.services.region.requests)
        slider=w.sliders['overall_amount']; slider.setValue(slider.value()+1); slider.sliderReleased.emit(); released_at=w._slider_release[0]
        wait_until(app, lambda: w.last_slider_latency_ms is not None)  # the paint that closes the measurement
        assert len(w.services.region.requests)-before==1
        request_latency=(w.services.region.requests[-1][2]-released_at)*1000
        # W22A: latency is measured and printed, not gated; the real speed check is W39.
        assert w.last_slider_latency_ms is not None
        assert w.services.region.thread_ids[-1]!=threading.get_ident()
        print(f"slider release to render request: {request_latency:.3f} ms; Qt paint: {w.last_slider_latency_ms:.3f} ms")
    finally: w.close()


def test_preview_full_runs_in_worker_thread(app):
    w=window(app)
    try:
        w.set_frame(FakeArrays()); w.preview_full()
        assert w._render_thread.isRunning() or w.stage_label.text()=='Preview full complete'
        # W48: event-driven wait for completion (was a fixed 100 ms qWait; the render thread can finish later under load)
        wait_until(app, lambda: w.stage_label.text()=='Preview full complete', timeout=120)
        assert w.stage_label.text()=='Preview full complete'
        assert w.full_view.after is not None
    finally: w.close()


def test_old_queued_paint_cannot_count_for_new_slider_release(app):
    w=window(app); w.set_frame(FakeArrays(),'frame.rw2','frame_data')
    try:
        QTest.qWait(300); app.processEvents()
        old_generation=w._render_generation
        old_result=w.services.region.render_region(w.frame,w.mask,w.params,Rect(0,0,400,600))
        w._slider_release=(time.perf_counter(),old_generation)
        w._region_completed(old_generation,old_result)
        old_revision=w.inset_view.paint_revision
        slider=w.sliders['overall_amount']; slider.setValue(slider.value()+1); slider.sliderReleased.emit()
        new_release=w._slider_release; new_generation=w._render_generation; w._render_timer.stop()
        w.inset_view.painted.emit(old_revision,old_generation)
        assert w._slider_release==new_release and w.last_slider_latency_ms is None
        new_result=w.services.region.render_region(w.frame,w.mask,w.params,Rect(0,0,400,600))
        w._region_completed(new_generation,new_result)
        QTest.qWait(30); app.processEvents()
        assert w.last_slider_latency_ms is not None and w._slider_release is None
    finally: w.close()


def test_late_full_preview_does_not_replace_new_frame(app,monkeypatch):
    w=window(app); gate=Event(); w.services.region.full_gate=gate
    w.set_frame(FakeArrays(view_value=.18),'A.rw2','A_frame'); w.preview_full()
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName',lambda *a,**k:('B.rw2',''))
    try:
        assert w.services.region.full_started.wait(1)
        w.services.frames.status=FrameStatus.COMPLETE; w.services.frames.frame_dirs['B.rw2']='B_frame'
        w.services.frames.arrays_by_dir['B_frame']=FakeArrays(view_value=.78)
        w.services.frames.masks_by_dir['B_frame']=np.zeros((600,400),dtype='float32')
        w.open_raw()
        assert float(w.full_view.before[0,0,0])==pytest.approx(.78,abs=.001)
        gate.set(); QTest.qWait(100); app.processEvents()
        assert float(w.full_view.before[0,0,0])==pytest.approx(.78,abs=.001)
        assert not w._busy
    finally: gate.set(); w.close()


def test_open_new_raw_autostarts_processing(app,monkeypatch):
    w=window(app)
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName',lambda *a,**k:('new.rw2',''))
    try:
        w.open_raw()
        assert w._busy and w.job is not None and w.cancel_button.isEnabled()
    finally: w.close()


def test_open_complete_raw_does_not_autostart(app,monkeypatch):
    w=window(app); w.services.frames.status=FrameStatus.COMPLETE
    w.services.frames.frame_dirs['saved.rw2']='saved_frame'
    w.services.frames.arrays_by_dir['saved_frame']=FakeArrays()
    w.services.frames.masks_by_dir['saved_frame']=np.full((600,400),.5,dtype='float32')
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName',lambda *a,**k:('saved.rw2',''))
    try:
        w.open_raw()
        assert not w._busy
    finally: w.close()


def test_autostart_vram_failure_warns_and_leaves_button_usable(app,monkeypatch):
    w=window(app); warned=[]
    w.services.worker.check_vram=lambda:SimpleNamespace(ok=False,message='no vram')
    monkeypatch.setattr('app.wp_ui.window.QMessageBox.warning',lambda *a,**k:warned.append(a[2]))
    monkeypatch.setattr('app.wp_ui.window.QFileDialog.getOpenFileName',lambda *a,**k:('new.rw2',''))
    try:
        w.open_raw()
        assert warned==['no vram'] and not w._busy and w.process_button.isEnabled()
    finally: w.close()
