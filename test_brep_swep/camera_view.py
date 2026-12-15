"""Smooth mouse controls for the sweep BRep viewer."""
import numpy as np
from PySide6 import QtCore
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor


class SweepInteractor(QVTKRenderWindowInteractor):
    def __init__(self, parent, renderer):
        super().__init__(parent)
        self.renderer = renderer
        self.last_position = None
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setToolTip('左键拖动旋转；中键或右键拖动平移；滚轮以鼠标位置为中心缩放。')

    def mousePressEvent(self, event):
        self.last_position = event.position()
        event.accept()

    def mouseReleaseEvent(self, event):
        self.last_position = None
        event.accept()

    def mouseMoveEvent(self, event):
        if self.last_position is None or not self.renderer.VisibleActorCount():
            return
        now = event.position()
        dx, dy = now.x() - self.last_position.x(), now.y() - self.last_position.y()
        self.last_position = now
        camera = self.renderer.GetActiveCamera()
        if (event.buttons() & (QtCore.Qt.MouseButton.MiddleButton | QtCore.Qt.MouseButton.RightButton)
                or event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier):
            focal = np.asarray(camera.GetFocalPoint())
            position = np.asarray(camera.GetPosition())
            forward = focal - position
            distance = np.linalg.norm(forward)
            if distance < 1e-12:
                return
            forward /= distance
            right = np.cross(forward, camera.GetViewUp())
            norm = np.linalg.norm(right)
            if norm < 1e-12:
                return
            right /= norm
            up = np.cross(right, forward)
            scale = (2 * camera.GetParallelScale() / max(self.height(), 1)
                     if camera.GetParallelProjection()
                     else 2 * distance * np.tan(np.radians(camera.GetViewAngle()) / 2) / max(self.height(), 1))
            movement = (-dx * right + dy * up) * scale
            camera.SetFocalPoint(*(focal + movement))
            camera.SetPosition(*(position + movement))
        else:
            camera.Azimuth(-dx * .4)
            camera.Elevation(dy * .4)
            camera.OrthogonalizeViewUp()
        self.renderer.ResetCameraClippingRange()
        self.GetRenderWindow().Render()
        event.accept()

    def wheelEvent(self, event):
        if not self.renderer.VisibleActorCount():
            event.accept()
            return
        camera = self.renderer.GetActiveCamera()
        width, height = self.GetRenderWindow().GetSize()
        x = event.position().x() * width / max(self.width(), 1)
        y = height - event.position().y() * height / max(self.height(), 1)
        self.renderer.SetWorldPoint(*camera.GetFocalPoint(), 1.)
        self.renderer.WorldToDisplay()
        depth = self.renderer.GetDisplayPoint()[2]

        def at_cursor():
            self.renderer.SetDisplayPoint(x, y, depth)
            self.renderer.DisplayToWorld()
            point = np.asarray(self.renderer.GetWorldPoint(), dtype=float)
            return point[:3] / point[3] if abs(point[3]) > 1e-12 else None

        before = at_cursor()
        factor = 1.15 ** (event.angleDelta().y() / 120.)
        if camera.GetParallelProjection():
            camera.SetParallelScale(camera.GetParallelScale() / factor)
        else:
            camera.Dolly(factor)
        after = at_cursor()
        if before is not None and after is not None:
            movement = before - after
            camera.SetFocalPoint(*(np.asarray(camera.GetFocalPoint()) + movement))
            camera.SetPosition(*(np.asarray(camera.GetPosition()) + movement))
        self.renderer.ResetCameraClippingRange()
        self.GetRenderWindow().Render()
        event.accept()
