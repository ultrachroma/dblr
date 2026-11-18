"""ImageCanvas: before/after split canvas with overlay and brush input (moved verbatim from window.py)."""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QPushButton, QWidget

from app.wp_ui.theme import TOKENS as T


def _display_image(a):
    """Convert encoded sRGB float to uint8 only at final display boundary."""
    return np.rint(np.clip(np.asarray(a, dtype=np.float32), 0, 1) * 255).astype(np.uint8)


BOKEH_TINT_RGB = (255, 0, 0)  # W33: red tint of the bokeh map (S6)


def bokeh_blend(img_rgb_u8, b):
    """W33 Show bokeh map: per pixel out = img*(1-b) + red*b, with b the bokeh map (0..1). Same blend the overlay paints."""
    img = np.asarray(img_rgb_u8, dtype=np.float32)
    bb = np.clip(np.asarray(b, dtype=np.float32), 0, 1)[..., None]
    return img * (1 - bb) + np.asarray(BOKEH_TINT_RGB, np.float32) * bb


class ImageCanvas(QWidget):
    panned = Signal(object)
    stroke = Signal(object)
    painted = Signal(int, int)
    divider_changed = Signal(float, bool)  # (split 0..1, final: True on release)
    scale_changed = Signal(float)           # displayed scale in percent (screen px per image px)
    face_clicked = Signal(float, float)     # W34: add-face click mode, image pixel coords (frame space)
    DIVIDER_HIT_PX = 6
    ZOOM_MIN_PCT = 10.0
    ZOOM_MAX_PCT = 1600.0
    def __init__(self, parent=None):
        super().__init__(parent); self.before=None; self.after=None; self.split=.5; self.zoom=1.0; self.image_origin=(0,0)
        self.paint_revision=0; self.paint_generation=-1; self._qcache={}; self._scaled={}; self._paint_failed=None  # W52: uint8 QImage per array (paint was 200 ms at 2048 px), last paint error
        self.overlay=None; self.overlay_colour='#ff3b30'; self.overlay_opacity=.35; self.overlay_hidden=False
        self.bokeh=None  # W33: bokeh map crop (H,W float) or None = no tint
        self.center=(0.0,0.0); self._press=None; self._stroke_points=[]; self.brush_enabled=False; self.setMinimumSize(200,160)
        self.empty_text='Open a RAW frame'; self.badges={}
        self._target=None; self._divider_drag=False; self.setMouseTracking(True); self._last_pct=None
        self.pan_locked_when_fits=False  # full frame: no pan while the image fits the pane (zoom <= 1)
        self.brush_size_px=None; self.brush_feather_px=0.0; self._hover=None  # W28: brush ring (image px), pointer in widget coords
        self.mask_view_data=None  # W28: mask shown as grayscale instead of the image (None = off)
        self.face_boxes=[]  # W34: [(x0, y0, x1, y1, masked)] in frame pixels; drawn on top
        self.add_mode=False  # W34: next left click reports a face point instead of starting a stroke/pan
    def set_face_boxes(self,boxes):
        self.face_boxes=[(float(b[0]),float(b[1]),float(b[2]),float(b[3]),bool(m)) for b,m in boxes]; self.update()
    def set_add_mode(self,on):
        self.add_mode=bool(on); self.setCursor(Qt.CursorShape.CrossCursor if self.add_mode else Qt.CursorShape.ArrowCursor)
    def image_to_view(self,x,y):
        """Inverse of _image_point: frame pixel (x, y) -> widget coords (same mapping paintEvent uses). None if no image."""
        if self.before is None: return None
        h,w=self.before.shape[:2]; scale=min(self.width()/w,self.height()/h)*self.zoom
        cx,cy=self.center[0]-self.image_origin[0],self.center[1]-self.image_origin[1]
        return ((x-self.image_origin[0]-cx)*scale+self.width()/2,(y-self.image_origin[1]-cy)*scale+self.height()/2)
    def _divider_x(self,target=None):
        """Divider x in widget coords. W52: split is the divider position itself (= slider value/100): BEFORE left of the line, AFTER right of it.
        split=0 -> line at the left edge (all AFTER); split=1 -> line at the right edge (all BEFORE)."""
        t=target or self._target
        return None if t is None else t.left()+t.width()*self.split
    def _on_divider(self,x):
        if self.after is None or self.brush_enabled or self.mask_view_data is not None: return False
        dx=self._divider_x()
        return dx is not None and abs(x-dx)<=self.DIVIDER_HIT_PX
    def set_badge(self,key,text=None):
        """Add (text) or remove (None) a small corner badge keyed by `key`."""
        if text is None: self.badges.pop(key,None)
        else: self.badges[key]=str(text)
        self.update()
    def _draw_badges(self,p):
        y=8
        for text in self.badges.values():
            r=QRectF(8,y,p.fontMetrics().horizontalAdvance(text)+12,18); p.fillRect(r,QColor(T['canvas'])); p.setPen(QColor(T['text_secondary'])); p.drawText(r,Qt.AlignmentFlag.AlignCenter,text); y+=22
    def set_images(self,before,after=None,origin=(0,0),generation=None): self.before=before; self.after=after; self.image_origin=origin; self.paint_generation=-1 if generation is None else generation; self.paint_revision+=1; self._qcache.clear(); self._scaled.clear(); self.update()
    def set_overlay(self,mask,colour,opacity,hidden): self.overlay=mask; self.overlay_colour=colour; self.overlay_opacity=opacity; self.overlay_hidden=hidden; self.update()
    def set_bokeh(self,b): self.bokeh=None if b is None else np.asarray(b); self.update()
    def set_brush_ring(self,size_px,feather_px):
        """W28: brush diameter and feather in image pixels (as BrushSettings); the ring shows the painted stroke edge."""
        self.brush_size_px=float(size_px); self.brush_feather_px=float(feather_px); self.update()
    def brush_ring_radii(self):
        """Ring radii in screen px: (outer r, inner r_in) with r = size/2, r_in = max(r - feather, 0), times screen px per image px.
        None when no image or no brush size. Same rule as wp_mask.engine._coverage."""
        fit=self._fit_scale()
        if fit is None or self.brush_size_px is None: return None
        s=fit*self.zoom; r=self.brush_size_px/2.0
        return r*s, max(r-self.brush_feather_px,0.0)*s
    def brush_ring_visible(self):
        """W28: ring drawn only while Edit mask is on, the pointer is over this view and there is a brush size and image."""
        radii=self.brush_ring_radii()
        return bool(radii) and self.brush_enabled and self._hover is not None and self.rect().contains(self._hover.toPoint())
    def _draw_brush_ring(self,p):
        if not self.brush_ring_visible(): return
        r,rin=self.brush_ring_radii(); c=self._hover
        p.save(); p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255,255,255,120),1)); p.drawEllipse(c,rin,rin)   # faint: full-strength edge (r_in)
        p.setPen(QPen(QColor('#ffffff'),1)); p.drawEllipse(c,r,r)              # solid: painted edge (r)
        p.restore()
    def set_mask_view(self,mask):
        """W28: show `mask` (H,W, 0..1) as grayscale at full opacity; None restores the normal view."""
        self.mask_view_data=None if mask is None else np.asarray(mask); self.update()
    def leaveEvent(self,e):
        self._hover=None; self.update(); super().leaveEvent(e)
    def resizeEvent(self,e):
        super().resizeEvent(e); self.update()  # W44: whole pane repainted after any size change (maximize on a very wide monitor left stale strips)
    def set_center(self,point): self.center=tuple(map(float,point)); self.panned.emit(self.center); self.update()
    def mousePressEvent(self,e):
        if e.button()==Qt.MouseButton.LeftButton and self.before is not None and self.add_mode:
            pt=self._image_point(e.position()); self.face_clicked.emit(float(pt[0]),float(pt[1])); return
        if e.button()==Qt.MouseButton.LeftButton and self.before is not None:
            if self._on_divider(e.position().x()):
                self._divider_drag=True; return
            self._press=e.position()
            if self.brush_enabled:self._stroke_points=[self._image_point(e.position())]
    def mouseMoveEvent(self,e):
        self._hover=e.position()
        if self.brush_enabled: self.update()
        if self._divider_drag:
            w=self._target.width() if self._target is not None else 0
            if w>0:
                self.split=min(1.0,max(0.0,(e.position().x()-self._target.left())/w))
                self.divider_changed.emit(self.split,False); self.update()
            return
        if self._press is None and self.before is not None and not self.brush_enabled:
            self.setCursor(Qt.CursorShape.SplitHCursor if self._on_divider(e.position().x()) else Qt.CursorShape.ArrowCursor)
        if self._press is not None and self.before is not None:
            if self.brush_enabled:
                self._stroke_points.append(self._image_point(e.position())); return
            if self.pan_locked_when_fits and self.zoom<=1.0: return
            delta=e.position()-self._press; self._press=e.position()
            h,w=self.before.shape[:2]; self.set_center((self.center[0]-delta.x()*w/max(1,self.width()),self.center[1]-delta.y()*h/max(1,self.height())))
    def mouseReleaseEvent(self,e):
        if self._divider_drag:
            self._divider_drag=False; self.divider_changed.emit(self.split,True); return
        if self.brush_enabled and self._stroke_points:self.stroke.emit(tuple(self._stroke_points))
        self._press=None; self._stroke_points=[]
    def _image_point(self,pos):
        if self.before is None:return None
        h,w=self.before.shape[:2]; scale=min(self.width()/w,self.height()/h)*self.zoom
        cx,cy=self.center[0]-self.image_origin[0],self.center[1]-self.image_origin[1]
        return (self.image_origin[0]+cx+(pos.x()-self.width()/2)/max(scale,1e-6),self.image_origin[1]+cy+(pos.y()-self.height()/2)/max(scale,1e-6))
    def _fit_scale(self):
        if self.before is None: return None
        h,w=self.before.shape[:2]; return min(self.width()/w,self.height()/h)
    def scale_percent(self):
        """Displayed scale = screen pixels per image pixel, in percent (zoom 1 = fit-to-pane)."""
        fit=self._fit_scale(); return None if fit is None else fit*self.zoom*100.0
    def set_scale_percent(self,pct):
        """Set zoom so the displayed scale is `pct` %, clamped to 10..1600 %. Returns the applied percent, or None if no image."""
        fit=self._fit_scale()
        if fit is None or fit<=0: return None
        pct=min(self.ZOOM_MAX_PCT,max(self.ZOOM_MIN_PCT,float(pct)))
        self.zoom=pct/100.0/fit; self.update(); self.emit_scale(); return pct
    def emit_scale(self):
        pct=self.scale_percent()
        if pct is not None and pct!=self._last_pct: self._last_pct=pct; self.scale_changed.emit(pct)
    def wheelEvent(self,e):
        self.zoom=max(.1,min(16.,self.zoom*(1.1 if e.angleDelta().y()>0 else 1/1.1))); self.update(); self.emit_scale(); self.panned.emit(self.center)
    def paintEvent(self,e):
        """W52: the painter is always ended and a failing paint is logged, never left half-painted with the painter active (an exception here
        used to leave the Python painter alive, so every later paint of this widget failed and the pane showed only stale fragments)."""
        p=QPainter(self)
        try: self._paint(p)
        except Exception as exc:
            if self._paint_failed!=repr(exc): logging.getLogger('deblur').error('canvas paint failed: %r',exc,exc_info=True)
            self._paint_failed=repr(exc)
        else: self._paint_failed=None
        finally:
            if p.isActive(): p.end()
    def _qimage(self,key,a):
        """W52: display QImage of array `a` (key 'before'/'after'), converted once per array instead of on every paint."""
        hit=self._qcache.get(key)
        if hit is not None and hit[0] is a: return hit[1]
        x=_display_image(a); img=QImage(x.data,x.shape[1],x.shape[0],x.strides[0],QImage.Format.Format_RGB888).copy(); self._qcache[key]=(a,img); return img
    def _draw_pixels(self,p,key,a,target):
        """W52b: draw array `a` into `target` with the simplest raster path that matches the zoom, never one huge scaled blit.
        Downscale (displayed scale < 1): smooth-scaled once per (image, size) to the target size, then blitted 1:1 at an integer origin.
        Upscale / 1:1: only the visible part of the image is drawn (source rect), so no destination rect beyond the pane (zoom 16x of 2048 px = 32768 px)."""
        img=self._qimage(key,a); iw,ih=img.width(),img.height()
        if iw==0 or ih==0 or target.width()<=0 or target.height()<=0: return
        sc=target.width()/iw
        if sc<1.0:
            tw,th=max(1,round(target.width())),max(1,round(target.height())); hit=self._scaled.get(key)
            if hit is None or hit[0] is not img or hit[1]!=(tw,th):
                hit=(img,(tw,th),img.scaled(tw,th,Qt.AspectRatioMode.IgnoreAspectRatio,Qt.TransformationMode.SmoothTransformation)); self._scaled[key]=hit
            p.drawImage(QPointF(round(target.left()),round(target.top())),hit[2]); return
        vis=target.intersected(QRectF(self.rect()))
        if vis.isEmpty(): return
        k=iw/target.width(); kh=ih/target.height()
        p.drawImage(vis,img,QRectF((vis.left()-target.left())*k,(vis.top()-target.top())*kh,vis.width()*k,vis.height()*kh))
    def _paint(self,p):
        p.fillRect(self.rect(),QColor(T['canvas']))
        if self.before is None: self._target=None; p.setPen(QColor(T['text_secondary'])); p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,self.empty_text); self._draw_badges(p); return
        h,w=self.before.shape[:2]; scale=min(self.width()/w,self.height()/h)*self.zoom; dw,dh=w*scale,h*scale
        cx,cy=self.center[0]-self.image_origin[0],self.center[1]-self.image_origin[1]
        target=QRectF(self.width()/2-cx*scale,self.height()/2-cy*scale,dw,dh); self._target=target
        if self.mask_view_data is not None:  # W28: mask view replaces image, colour overlay, bokeh tint and divider
            g=np.clip(np.asarray(self.mask_view_data,dtype=np.float32),0,1); v=np.rint(g*255).astype(np.uint8)
            rgb=np.ascontiguousarray(np.repeat(v[:,:,None],3,axis=2))
            p.drawImage(target,QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy())
            self._draw_brush_ring(p); self._draw_badges(p); self.emit_scale(); self.painted.emit(self.paint_revision,self.paint_generation)
            return
        self._draw_pixels(p,'before',self.before,target)
        if self.after is not None:
            # BEFORE left of divider, AFTER right of divider (note 14/31); divider position is a fraction of the displayed image (note 2).
            x=self._divider_x(target)
            p.save(); p.setClipRect(QRectF(x,target.top(),target.right()-x,target.height())); self._draw_pixels(p,'after',self.after,target); p.restore()
            p.setPen(QPen(QColor('#ffffff'),1)); p.drawLine(QPointF(x,target.top()),QPointF(x,target.bottom()))
        if self.overlay is not None and not self.overlay_hidden:
            mask=np.clip(np.asarray(self.overlay,dtype=np.float32),0,1); color=QColor(self.overlay_colour)
            rgba=np.empty((*mask.shape,4),np.uint8); rgba[:,:,:3]=(color.red(),color.green(),color.blue()); rgba[:,:,3]=np.rint(mask*self.overlay_opacity*255).astype(np.uint8)
            overlay=QImage(rgba.data,rgba.shape[1],rgba.shape[0],rgba.strides[0],QImage.Format.Format_RGBA8888).copy(); p.drawImage(target,overlay)
        if self.bokeh is not None:  # W33: alpha = b, so the paint is exactly bokeh_blend; independent of 'Hide mask overlay' (W33-V)
            bk=np.clip(np.asarray(self.bokeh,dtype=np.float32),0,1)
            rgba=np.empty((*bk.shape,4),np.uint8); rgba[:,:,:3]=BOKEH_TINT_RGB; rgba[:,:,3]=np.rint(bk*255).astype(np.uint8)
            tint=QImage(rgba.data,rgba.shape[1],rgba.shape[0],rgba.strides[0],QImage.Format.Format_RGBA8888).copy(); p.drawImage(target,tint)
        self._draw_face_boxes(p); self._draw_brush_ring(p); self._draw_badges(p); self.emit_scale(); self.painted.emit(self.paint_revision,self.paint_generation)
    def _draw_face_boxes(self,p):
        """W34: face boxes on inset and full frame. Thicker, solid line = masked (enabled); thin dashed = off."""
        if not self.face_boxes: return
        tl=self.image_to_view(0,0); br=self.image_to_view(self.before.shape[1],self.before.shape[0])
        if tl is None or br is None: return
        p.save(); p.setClipRect(QRectF(QPointF(*tl),QPointF(*br)).normalized().intersected(QRectF(self.rect())))  # W47/D3: boxes never leave the image (no lines in the pane margin)
        try: self._draw_face_boxes_clipped(p)
        finally: p.restore()
    def _draw_face_boxes_clipped(self,p):
        for x0,y0,x1,y1,masked in self.face_boxes:
            a=self.image_to_view(x0,y0); b=self.image_to_view(x1,y1)
            if a is None or b is None: continue
            pen=QPen(QColor('#ffd60a'),3 if masked else 1)
            if not masked: pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen); p.setBrush(Qt.BrushStyle.NoBrush); p.drawRect(QRectF(QPointF(*a),QPointF(*b)).normalized())


def face_view_rect(canvas,box):
    """W34 test helper: widget-space rectangle of a frame-pixel box on `canvas` (None if no image)."""
    a=canvas.image_to_view(box[0],box[1]); b=canvas.image_to_view(box[2],box[3])
    return None if a is None or b is None else QRectF(QPointF(*a),QPointF(*b)).normalized()


class ZoomControl(QWidget):
    """Zoom presets 50/100/200 % and a percent readout; click the readout to type a value (notes 3, 5).

    Emits `requested(pct)`; the owner applies it to the canvas and feeds `set_percent` back.
    Invalid text is rejected and the previous value is shown again.
    """
    requested = Signal(float)
    PRESETS = (50, 100, 200)

    def __init__(self, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self); row.setContentsMargins(8, 0, 8, 0); row.setSpacing(6)
        row.addWidget(QLabel('Zoom'))
        for pct in self.PRESETS:
            b = QPushButton(f'{pct} %'); b.setFixedHeight(22)
            b.clicked.connect(lambda _=False, v=pct: self.requested.emit(float(v)))
            row.addWidget(b)
        self.edit = QLineEdit(); self.edit.setFixedWidth(72); self.edit.setToolTip('Click to type a zoom percent (10-1600), then Enter')
        self.edit.editingFinished.connect(self._typed)
        row.addWidget(self.edit); row.addStretch(1)
        self._current = None; self._shown = ''

    def _show(self, text):
        self._shown = text; self.edit.setText(text)

    def set_percent(self, pct):
        """Show the canvas scale. Skipped while the user is typing so the value is not overwritten."""
        self._current = pct
        if self.edit.hasFocus(): return
        self._show('-' if pct is None else f'{pct:.0f} %')

    def _typed(self):
        text = self.edit.text().strip()
        if text == self._shown: return  # unchanged: focus loss is not a request
        try:
            value = float(text.rstrip('%').strip())
        except ValueError:
            value = None
        if value is None or not (value > 0) or value != value or value == float('inf'):
            self._show('-' if self._current is None else f'{self._current:.0f} %'); return
        self._show(f'{value:.0f} %')  # display and remember, so focus loss does not re-send
        self.requested.emit(value)
