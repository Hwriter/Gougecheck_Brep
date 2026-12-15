import numpy as np
from classify import classify_clsf
from visual import display_points, frame, category_for


def test_display_applies_msys_and_preserves_arc_endpoints():
    result = classify_clsf('MSYS/10,20,30,0,1,0,-1,0,0\nGOTO/1,0,0\nCIRCLE/0,0,0,0,0,-1,1\nGOTO/0,1,0')
    rotation, origin = frame(result['msys'])
    points = display_points(result['motions'][0], rotation, origin)
    assert len(points) > 2
    assert np.allclose(points[0], [10,21,30])
    assert np.allclose(points[-1], [9,20,30])


def test_categories_keep_lines_separate_and_group_unrecognized():
    assert category_for('水平直线') == '水平直线'
    assert category_for('垂直直线') == '垂直直线'
    assert category_for('斜向直线') == '斜向直线'
    assert category_for('螺旋下降') == '螺旋下降'
    assert category_for('循环未展开') == '其他'
