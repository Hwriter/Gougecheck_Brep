import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from run import Window
from sweep_engine import Tool, Path, build_sweep


def test_real_sweep_camera_drag_pan_and_cursor_zoom():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = Window()
    try:
        window.resize(1000, 700)
        window.show()
        result = build_sweep(Tool(kind='ball', radius=3, height=10),
                             Path(kind='diagonal', length=12, drop=3))
        result['path_parameters'] = Path(kind='diagonal', length=12, drop=3)
        window.display(result)
        app.processEvents()
        viewer = window.viewer
        camera = window.renderer.GetActiveCamera()
        assert camera.GetParallelProjection()
        before = np.array(camera.GetPosition())
        p1, p2 = QtCore.QPointF(300, 250), QtCore.QPointF(350, 280)
        viewer.mousePressEvent(QtGui.QMouseEvent(QtCore.QEvent.Type.MouseButtonPress, p1, p1,
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier))
        viewer.mouseMoveEvent(QtGui.QMouseEvent(QtCore.QEvent.Type.MouseMove, p2, p2,
            QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier))
        viewer.mouseReleaseEvent(QtGui.QMouseEvent(QtCore.QEvent.Type.MouseButtonRelease, p2, p2,
            QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier))
        assert not np.allclose(camera.GetPosition(), before)
        focal = np.array(camera.GetFocalPoint())
        viewer.mousePressEvent(QtGui.QMouseEvent(QtCore.QEvent.Type.MouseButtonPress, p1, p1,
            QtCore.Qt.MouseButton.RightButton, QtCore.Qt.MouseButton.RightButton, QtCore.Qt.KeyboardModifier.NoModifier))
        viewer.mouseMoveEvent(QtGui.QMouseEvent(QtCore.QEvent.Type.MouseMove, p2, p2,
            QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.RightButton, QtCore.Qt.KeyboardModifier.NoModifier))
        viewer.mouseReleaseEvent(QtGui.QMouseEvent(QtCore.QEvent.Type.MouseButtonRelease, p2, p2,
            QtCore.Qt.MouseButton.RightButton, QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier))
        assert not np.allclose(camera.GetFocalPoint(), focal)
        old_scale = camera.GetParallelScale()
        renderer = window.renderer
        def point_under_cursor():
            width, height = viewer.GetRenderWindow().GetSize()
            renderer.SetWorldPoint(*camera.GetFocalPoint(), 1.)
            renderer.WorldToDisplay()
            depth = renderer.GetDisplayPoint()[2]
            renderer.SetDisplayPoint(p1.x() * width / viewer.width(),
                                     height - p1.y() * height / viewer.height(), depth)
            renderer.DisplayToWorld()
            point = np.array(renderer.GetWorldPoint())
            return point[:3] / point[3]
        old_point = point_under_cursor()
        wheel = QtGui.QWheelEvent(p1, p1, QtCore.QPoint(), QtCore.QPoint(0, 120),
            QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier,
            QtCore.Qt.ScrollPhase.NoScrollPhase, False)
        viewer.wheelEvent(wheel)
        assert camera.GetParallelScale() < old_scale
        assert np.allclose(point_under_cursor(), old_point, atol=1e-8)
        window.fit()
        assert camera.GetParallelScale() > 0
    finally:
        window.close()
        app.processEvents()


def test_bull_demo_switches_real_shapes_without_resetting_camera():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = Window()
    try:
        window.resize(1000, 700)
        window.show()
        path = Path(kind='diagonal', length=12, drop=3)
        result = build_sweep(Tool(kind='bull', radius=3, corner=.8, height=10), path)
        result['path_parameters'] = path
        window.completed(('ok', result))
        app.processEvents()
        assert window.construction_stage.isEnabled()
        camera = window.renderer.GetActiveCamera()
        position, scale = camera.GetPosition(), camera.GetParallelScale()
        was_tool_visible = window.shows['tool'].isChecked()
        for stage in ('disk', 'disk_sweep', 'rounded', 'shaft', 'final'):
            window.construction_stage.setCurrentIndex(window.construction_stage.findData(stage))
            app.processEvents()
            shape = result['shape'] if stage == 'final' else result['construction'][stage]
            vertices, _ = shape.tessellate(.04, .10)
            points = np.array([[p.x, p.y, p.z] for p in vertices])
            lo, hi = points.min(axis=0), points.max(axis=0)
            expected = (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
            assert np.allclose(window.actors['sweep'].GetBounds(), expected, atol=1e-5)
            assert np.allclose(camera.GetPosition(), position)
            assert camera.GetParallelScale() == scale
            if stage != 'final':
                assert not window.shows['tool'].isChecked()
        assert window.shows['tool'].isChecked() == was_tool_visible
        assert window.result['shape'] is result['shape']
    finally:
        window.close()
        app.processEvents()
