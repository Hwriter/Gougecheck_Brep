import numpy as np
import cadquery as cq
from PySide6 import QtCore, QtGui, QtWidgets

import run


def test_projection_plane_remains_inside_clipping_range_when_zooming_out():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = run.Window()
    try:
        window.resize(1100, 700)
        window.show()
        app.processEvents()
        viewer = window.result_viewers[1]
        renderer = window.result_renderers[1]
        viewer.projection_2d = True
        renderer.AddActor(run.line_actor_for([(-10, 0, .01), (10, 0, .01)]))
        camera = renderer.GetActiveCamera()
        camera.ParallelProjectionOn()
        camera.SetFocalPoint(0, 0, 0)
        camera.SetPosition(0, 0, 1)
        camera.SetParallelScale(10)
        position = QtCore.QPointF(viewer.width() / 2, viewer.height() / 2)
        for _ in range(65):
            event = QtGui.QWheelEvent(position, position, QtCore.QPoint(), QtCore.QPoint(0, -120),
                                      QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier,
                                      QtCore.Qt.ScrollPhase.NoScrollPhase, False)
            viewer.wheelEvent(event)
        near, far = camera.GetClippingRange()
        depth = camera.GetPosition()[2] - .01
        assert near < depth < far
    finally:
        window.close()
        app.processEvents()


def test_sample_preview_does_not_change_loaded_source():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = run.Window()
    try:
        window.samples.addItem('preview one', 'preview-one.prt')
        window.samples.addItem('preview two', 'preview-two.prt')
        one, two = window.samples.count() - 2, window.samples.count() - 1
        window.source.setText('loaded.prt')
        window.result = {'loaded': True}
        window.samples.setCurrentIndex(one)
        window.samples.setCurrentIndex(two)
        app.processEvents()
        assert window.source.text() == 'loaded.prt'
        assert window.result == {'loaded': True}
        window.samples.activated.emit(two)
        assert window.source.text() == 'preview-two.prt'
        assert window.result is None
    finally:
        window.close()
        app.processEvents()


def test_projection_fit_includes_long_intersection_not_entire_candidate_edge():
    data = {'projected_edges': [np.array([[0., 0.], [100., 20.]])],
            'edges': [np.array([[-1000., -1000.], [1000., 1000.]])],
            'point': np.array([40., 8.]), 'boundary_point': np.array([40., 8.01])}
    for aspect in (.5, 1., 2.):
        center, scale = run.projection_fit_frame(data, aspect)
        assert np.allclose(center, [50., 10.])
        assert scale > 10.
        assert scale * aspect > 50.
        assert scale < 200.


def test_path_visibility_in_tree_and_selected_result():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = run.Window()
    identity = np.eye(4).tolist()
    fixed = {'target_layer': 36, 'display_bases': {'36': identity},
             'transforms': {'36': {'matrix': identity}}, 'default_basis': 36}
    motion = {'kind': '水平直线', 'rapid': False, 'start': [0, 0, 0],
              'end': [2, 0, 0], 'axis': [0, 0, 1]}
    operation = {'identifier': 'op', 'name': 'op', 'fixture_layer': 36,
                 'msys': [0, 0, 0, 1, 0, 0, 0, 1, 0], 'motions': [motion]}
    shape = cq.Solid.makeBox(1, 1, 1)
    row = {'name': 'op', 'kind': '水平直线', 'lines': '[1]', 'status': '干涉',
           'volume': 1., 'workpiece': shape, 'common': shape, 'sweep': shape,
           'operation': operation, 'path_motions': [motion]}
    try:
        window.result = {'fixed_frame': fixed, 'source': ''}
        window.view.set_selection([operation], {}, fixed)
        assert window.view.line_actors
        window.view.show_paths.setChecked(False)
        window.view.set_selection([operation], {}, fixed)
        assert all(not actor.GetVisibility() for actor in window.view.line_actors.values())
        window.complete_check(([row], False, None))
        window.results.selectRow(0)
        app.processEvents()
        assert window._result_path_actors
        assert all(not actor.GetVisibility() for actor in window._result_path_actors)
        window.view.show_paths.setChecked(True)
        assert all(actor.GetVisibility() for actor in window._result_path_actors)
        window.view.show_paths.setChecked(False)
        assert all(not actor.GetVisibility() for actor in window._result_path_actors)
        window.projection_toggle.setChecked(True)
        app.processEvents()
        assert window._projection_path_actor is not None
        assert not window._projection_path_actor.GetVisibility()
        window.view.show_paths.setChecked(True)
        assert window._projection_path_actor.GetVisibility()
    finally:
        window.close()
        app.processEvents()
