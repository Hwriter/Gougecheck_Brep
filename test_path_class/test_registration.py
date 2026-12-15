import numpy as np
import pytest
from fixed_registration import operation_display_matrix
from visual import PathView, display_points, frame


def test_fixed_fixture_matrices_match_service_composition_order():
    m = np.array([[-1,0,0,17],[0,1,0,5],[0,0,-1,-10],[0,0,0,1]], dtype=float)
    fixed = {'display_bases':{'1':np.linalg.inv(m).tolist(),'36':np.eye(4).tolist()},
             'transforms':{'1':{'matrix':m.tolist()},'36':{'matrix':np.eye(4).tolist()}}, 'errors':{}}
    op1, op2 = {'fixture_layer':1}, {'fixture_layer':36}
    assert np.allclose(operation_display_matrix(fixed, 1, op1), np.eye(4))
    assert np.allclose(operation_display_matrix(fixed, 1, op2), np.linalg.inv(m))
    assert np.allclose(operation_display_matrix(fixed, 36, op1), m)
    assert np.allclose(operation_display_matrix(fixed, 36, op2), np.eye(4))
    msys = [3,4,5, 0,1,0, -1,0,0]
    rot, origin = frame(msys)
    mat = operation_display_matrix(fixed, 1, op2)
    result = display_points({'start':[1,0,0], 'end':[2,0,0]}, mat[:3,:3]@rot, mat[:3,:3]@origin+mat[:3,3])
    expected = mat @ np.array([3,5,5,1])
    assert np.allclose(result[0], expected[:3])


def test_missing_fixture_never_uses_identity_silently():
    fixed = {'display_bases':{'1':np.eye(4).tolist()},'transforms':{},'errors':{'36':'配准失败'}}
    with pytest.raises(ValueError, match='配准失败'):
        operation_display_matrix(fixed, 1, {'fixture_layer':36})


def test_view_applies_same_base_to_body_and_path():
    import pyvista as pv
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    view = PathView()
    m = np.array([[-1,0,0,17],[0,1,0,5],[0,0,-1,-10],[0,0,0,1]], dtype=float)
    fixed = {'display_bases':{'1':np.linalg.inv(m).tolist(),'36':np.eye(4).tolist()},
             'transforms':{'1':{'matrix':m.tolist()},'36':{'matrix':np.eye(4).tolist()}},
             'default_basis':1, 'target_instances':[{'body_id':'b','matrix':np.eye(4).tolist()}], 'errors':{}}
    mesh = pv.Cube(center=(1,2,3))
    op = {'name':'second', 'fixture_layer':36, 'body_ids':['b'],
          'msys':[3,4,5,0,1,0,-1,0,0],
          'motions':[{'kind':'水平直线', 'rapid':False, 'start':[1,0,0], 'end':[2,0,0]}]}
    try:
        assert not view.set_selection([op], {'b':mesh}, fixed)
        body = view.body_actors[0].GetMapper().GetInput()
        expected_body = np.linalg.inv(m) @ np.r_[mesh.points[0],1]
        assert np.allclose(body.GetPoint(0),expected_body[:3])
        path = view.line_actors[('水平直线',False,False)].GetMapper().GetInput()
        expected_point = np.linalg.inv(m) @ np.array([3,5,5,1])
        assert np.allclose(path.GetPoint(0),expected_point[:3])
        view.frame_mode.setCurrentIndex(view.frame_mode.findData('36'))
        body = view.body_actors[0].GetMapper().GetInput()
        path = view.line_actors[('水平直线',False,False)].GetMapper().GetInput()
        assert np.allclose(body.GetPoint(0),mesh.points[0])
        assert np.allclose(path.GetPoint(0),[3,5,5])
    finally:
        view.viewer.GetRenderWindow().Finalize()
        view.close()


def test_unmatched_operation_is_not_drawn_in_fixed_view():
    import pyvista as pv
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    view = PathView()
    fixed = {'display_bases':{'1':np.eye(4).tolist()}, 'transforms':{}, 'default_basis':1,
             'target_instances':[{'body_id':'b','matrix':np.eye(4).tolist()}], 'errors':{'36':'missing'}}
    op = {'name':'unmatched', 'fixture_layer':36, 'body_ids':['b'],
          'msys':[0,0,0,1,0,0,0,1,0],
          'motions':[{'kind':'水平直线','rapid':False,'start':[0,0,0],'end':[1,0,0]}]}
    try:
        warnings = view.set_selection([op], {'b':pv.Cube()}, fixed)
        assert warnings and not view.line_actors
        view.frame_mode.setCurrentIndex(view.frame_mode.findData('native'))
        assert ('水平直线',False,False) in view.line_actors
    finally:
        view.viewer.GetRenderWindow().Finalize()
        view.close()
