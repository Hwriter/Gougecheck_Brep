import math

import cadquery as cq
import pytest
from PySide6 import QtCore, QtWidgets

import run
from engine import cutter_tool, sweep_motion, common
from tool_info import describe_tool


def drill():
    return {'tool_name': 'D4.2', 'tool_dimensions': {'cutter_type': 2, 'cutter_subtype': 0,
            'diameter': 4.2, 'length': 75., 'point_angle': 118., 'lower_radius': 0.}}


def test_drill_tip_and_axial_sweep_use_prt_point_angle():
    tool = cutter_tool(drill())
    assert tool.kind == 'point'
    assert tool.cone_height == pytest.approx(2.1 / math.tan(math.radians(59.)))
    motion = {'kind': '\u5782\u76f4\u76f4\u7ebf', 'start': [0, 0, 3], 'end': [0, 0, -2.5], 'axis': [0, 0, 1]}
    swept = sweep_motion(motion, tool)
    assert swept.isValid()
    # The tip contains material near the axis but not near the cone's outer
    # radius at its bottom; this distinguishes it from a flat cylinder.
    inside = cq.Solid.makeBox(.02, .02, .02, cq.Vector(-.01, -.01, -2.4))
    outside = cq.Solid.makeBox(.02, .02, .02, cq.Vector(2., 0., -2.49))
    assert common(swept, inside)[1] > 0
    assert common(swept, outside)[1] == 0


def test_unverified_drill_geometry_and_compound_mill_remain_uncomputed():
    op = drill()
    op['tool_dimensions']['cutter_subtype'] = 3
    with pytest.raises(ValueError):
        cutter_tool(op)
    with pytest.raises(ValueError):
        cutter_tool({'tool_dimensions': {'cutter_type': 1, 'diameter': 2., 'length': 75.,
                                         'lower_radius': .2, 'tip_angle': .2}})


def test_flat_bottom_bull_diagonal_is_available_in_ggcheck():
    op = {'tool_dimensions': {'cutter_type': 1, 'diameter': 2., 'length': 75.,
                              'lower_radius': .2, 'tip_angle': 0.}}
    tool = cutter_tool(op)
    assert tool.kind == 'bull'
    motion = {'kind': '\u659c\u5411\u76f4\u7ebf', 'start': [0, 0, 0],
              'end': [6, 0, -1], 'axis': [0, 0, 1]}
    swept = sweep_motion(motion, tool)
    assert swept.isValid() and len(swept.Solids()) == 1
    from sweep_engine import make_tool
    pose = make_tool(tool).translate((3, 0, -.5))
    assert abs(pose.cut(swept).Volume()) < 1e-5


def test_tool_info_follows_selected_operation_and_old_failure_row():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = run.Window()
    op = dict(drill(), identifier='op', name='drilling')
    try:
        window.result = {'operations': [op], 'source': ''}
        window.by_id = {'op': op}
        item = QtWidgets.QTreeWidgetItem(['drilling', '4'])
        item.setData(0, QtCore.Qt.ItemDataRole.UserRole, 'op')
        window.ops.addTopLevelItem(item)
        window.ops.setCurrentItem(item)
        app.processEvents()
        assert '4.2' in window.tool_button.text()
        assert '118' in window.tool_button.toolTip()
        # Older snapshots have only the operation name on failed result rows.
        window.check_rows = [{'name': 'drilling', 'operation': None}]
        window.results.setRowCount(1)
        window.results.selectRow(0)
        app.processEvents()
        window.update_tool_info(True)
        assert 'D4.2' in window.tool_button.toolTip()
        assert '118' in window.tool_button.toolTip()
        assert 'D4.2' in describe_tool(op)[1]
    finally:
        window.close()
        app.processEvents()
