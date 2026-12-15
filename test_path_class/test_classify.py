import pytest
import json
import math
from classify import classify_clsf


def test_lines_rapid_and_geometry():
    result = classify_clsf('GOTO/0,0,0\nGOTO/2,0,0\nGOTO/2,0,-1\nRAPID\nGOTO/3,0,-2')
    assert [x['kind'] for x in result['motions']] == ['水平直线','垂直直线','斜向直线']
    assert [x['rapid'] for x in result['motions']] == [False,False,True]


@pytest.mark.parametrize(('end','expected'), [('0,1,0','圆弧'),('1,0,0','整圆'),('0,1,-1','螺旋下降'),('0,1,1','螺旋上升')])
def test_circle_types(end, expected):
    data = classify_clsf('GOTO/1,0,0\nCIRCLE/0,0,0,0,0,-1,1\nGOTO/'+end)
    row = data['motions'][0]
    assert row['kind'] == expected
    assert row['radius'] == 1
    assert isinstance(row['z_axis_parallel'], bool)
    assert row['circle_source'].startswith('CIRCLE/')
    json.dumps(row)
    assert row['angle_degrees'] == pytest.approx(360 if expected == '整圆' else 90)


def test_repeat_and_continuation():
    data = classify_clsf('GOTO/1,0,0\nCIRCLE/0,0,0,0,0,-1,$\n1,TIMES,2\nGOTO/0,1,-1')
    assert data['motions'][0]['kind'] == '螺旋下降'
    assert data['motions'][0]['angle_degrees'] == pytest.approx(450)


def test_bad_circle_is_not_a_line():
    data = classify_clsf('GOTO/1,0,0\nCIRCLE/0,0,0,0,0,-1,1\nGOTO/5,1,0')
    assert data['motions'][0]['kind'] == '未能分类'
    assert data['warnings']


def test_cycle_not_misclassified():
    data = classify_clsf('GOTO/0,0,10\nCYCLE/DRILL,RAPTO,2,FEDTO,-5\nGOTO/1,2,0\nCYCLE/OFF\nGOTO/2,3,10')
    assert all(x['kind'] != '循环未展开' for x in data['motions'])
    assert any(x.get('expanded_cycle') and not x['rapid'] and x['end'] == [1.,2.,-5.] for x in data['motions'])


def test_non_metric_rejected():
    with pytest.raises(ValueError,match='毫米'):
        classify_clsf('UNITS/INCH\nGOTO/0,0,0')


def test_msys_is_preserved():
    result = classify_clsf('MSYS/10,20,30,0,1,0,-1,0,0\nGOTO/1,0,0\nGOTO/2,0,0')
    assert result['msys'] == [10.,20.,30.,0.,1.,0.,-1.,0.,0.]


def test_goto_segments_are_not_relabelled_from_appearance():
    lines = ['GOTO/%.4f,%.4f,%.4f' % (2*math.cos(i*.05),2*math.sin(i*.05),-i*.001) for i in range(101)]
    result = classify_clsf('\n'.join(lines))
    assert len(result['motions']) == 100
    assert all(row['kind'] == '斜向直线' for row in result['motions'])
