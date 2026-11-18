"""NavigatorWidget: thumbnail navigator with viewport rectangle (moved verbatim from window.py)."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from app.contracts.params import Rect
from app.wp_ui.canvas import _display_image
from app.wp_ui.theme import TOKENS as T


class NavigatorWidget(QWidget):
    point_changed = Signal(object)
    def __init__(self,parent=None):
        super().__init__(parent); self.view=None; self.original_shape=None; self.viewport_rect=Rect(0,0,1024,1024); self.image_aspect=1.; self.setMinimumSize(140,120); self._drag=False
        self.inset_side=1024; self._last=None  # W21: white box side follows the inset area
    def set_view(self,view,thumbnail=None):
        a=np.asarray(view); h,w=a.shape[:2]; self.original_shape=(h,w); self.image_aspect=w/h
        if thumbnail is None:
            scale=min(1.,1024/max(h,w)); ys=np.minimum((np.arange(max(1,round(h*scale)))/scale).astype(int),h-1); xs=np.minimum((np.arange(max(1,round(w*scale)))/scale).astype(int),w-1)
            thumbnail=a[ys[:,None],xs[None,:]]
        self.view=np.asarray(thumbnail); self.update()
    def set_inset_side(self,side):
        self.inset_side=int(side)
        if self._last is not None: self.set_center(*self._last)
    def set_center(self,point,shape):
        self._last=(point,shape); h,w=shape; rw=min(self.inset_side,w); rh=min(self.inset_side,h)
        self.viewport_rect=Rect(max(0,min(w-rw,round(point[0]-rw/2))),max(0,min(h-rh,round(point[1]-rh/2))),rw,rh); self.update()
    def move_to_image_point(self,point): self.point_changed.emit(tuple(map(float,point)))
    def _bounds(self):
        if self.view is None:return QRectF()
        h,w=self.view.shape[:2]; scale=min(self.width()/w,self.height()/h); return QRectF((self.width()-w*scale)/2,(self.height()-h*scale)/2,w*scale,h*scale)
    def _point(self,pos):
        b=self._bounds(); h,w=self.view.shape[:2]
        oy,ox=self.original_shape
        return (min(ox,max(0,(pos.x()-b.left())*ox/max(1,b.width()))),min(oy,max(0,(pos.y()-b.top())*oy/max(1,b.height()))))
    def paintEvent(self,e):
        p=QPainter(self); p.fillRect(self.rect(),QColor(T['canvas']))
        if self.view is None:return
        h,w=self.view.shape[:2]; b=self._bounds()
        thumb=np.asarray(self.view,dtype=np.float32)
        q=_display_image(thumb); im=QImage(q.data,w,h,q.strides[0],QImage.Format.Format_RGB888).copy(); p.drawImage(b,im)
        source_h,source_w=self.original_shape
        rx=b.left()+self.viewport_rect.x*b.width()/source_w; ry=b.top()+self.viewport_rect.y*b.height()/source_h
        rw=max(2,b.width()*min(self.viewport_rect.w,source_w)/source_w); rh=max(2,b.height()*min(self.viewport_rect.h,source_h)/source_h)
        p.setPen(QPen(QColor(T['accent_hover']),2)); p.drawRect(QRectF(rx,ry,rw,rh))
    def mousePressEvent(self,e): self._drag=True; self.move_to_image_point(self._point(e.position()))
    def mouseMoveEvent(self,e):
        if self._drag:self.move_to_image_point(self._point(e.position()))
    def mouseReleaseEvent(self,e): self._drag=False
