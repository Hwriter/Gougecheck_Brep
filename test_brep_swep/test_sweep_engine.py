import math
import os
import tempfile

import pytest
import cadquery as cq

from sweep_engine import Path, Tool, build_sweep, make_tool, path_point, sample_path


KINDS = ['flat', 'point', 'ball', 'bull']


@pytest.mark.parametrize('kind', KINDS)
def test_tool_is_valid_and_tip_at_zero(kind):
    tool = make_tool(Tool(kind=kind))
    assert tool.isValid()
    assert tool.Volume() > 0
    assert tool.BoundingBox().zmin == pytest.approx(0, abs=1e-7)
    assert tool.BoundingBox().zmax == pytest.approx(10, abs=1e-7)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('path', [Path(kind='line', length=6),
                                   Path(kind='arc', radius=8, angle_degrees=90),
                                   Path(kind='arc', radius=8, angle_degrees=-90)])
def test_planar_sweeps_contain_intermediate_tool_poses(kind, path):
    result = build_sweep(Tool(kind=kind), path, 4)
    assert result['method'].startswith('analytic_')
    assert result['shape'].isValid()
    assert result['solid_count'] == 1
    assert result['volume'] > result['tool_volume']
    for fraction in (.19, .53, .81):
        pose = result['tool'].translate(path_point(path, fraction))
        assert abs(pose.cut(result['shape']).Volume()) < 1e-5


@pytest.mark.parametrize('drop', [0, 3, 10])
def test_flat_diagonal_exact_volume_and_intermediate_poses(drop):
    path = Path(kind='diagonal', length=6, drop=drop)
    result = build_sweep(Tool(kind='flat'), path, 4)
    # Volume of a cylinder Minkowski-summed with this line segment.
    expected = math.pi * 3**2 * 10 + 2 * 3 * 10 * 6 + math.pi * 3**2 * drop
    assert result['method'] == 'analytic_diagonal'
    assert result['volume'] == pytest.approx(expected, rel=1e-7)
    for fraction in (.13, .41, .77):
        assert abs(result['tool'].translate(path_point(path, fraction)).cut(result['shape']).Volume()) < 1e-5


@pytest.mark.parametrize('angle', [90, -90])
def test_flat_arc_volume(angle):
    path = Path(kind='arc', radius=8, angle_degrees=angle)
    result = build_sweep(Tool(kind='flat'), path, 4)
    # Tubular neighbourhood of a 90-degree circular arc, with round ends.
    expected = (2 * 3 * 8 * math.pi / 2 + math.pi * 3**2) * 10
    assert result['volume'] == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize('drop', [0, 3, 10])
def test_point_diagonal_contains_intermediate_poses(drop):
    path = Path(kind='diagonal', length=6, drop=drop)
    result = build_sweep(Tool(kind='point'), path, 4)
    assert result['method'] == 'analytic_diagonal'
    for fraction in (.13, .41, .77):
        assert abs(result['tool'].translate(path_point(path, fraction)).cut(result['shape']).Volume()) < 1e-5


@pytest.mark.parametrize('drop', [.01, 3, 10])
def test_ball_diagonal_contains_intermediate_poses(drop):
    path = Path(kind='diagonal', length=6, drop=drop)
    result = build_sweep(Tool(kind='ball'), path, 2)
    assert result['method'] == 'analytic_diagonal_round'
    assert result['shape'].isValid()
    for fraction in (0, .13, .41, .77, 1):
        assert abs(result['tool'].translate(path_point(path, fraction)).cut(result['shape']).Volume()) < 1e-5


@pytest.mark.parametrize('corner,drop', [(.2, 1), (.8, 3), (2.5, 10)])
def test_bull_diagonal_brep_contains_real_tool_poses(corner, drop):
    path = Path(kind='diagonal', length=6, drop=drop)
    result = build_sweep(Tool(kind='bull', radius=3, corner=corner, height=10), path)
    assert result['method'] == 'analytic_diagonal_bull'
    assert result['shape'].isValid()
    assert result['solid_count'] == 1
    for fraction in (0, .13, .41, .77, 1):
        pose = result['tool'].translate(path_point(path, fraction))
        assert abs(pose.cut(result['shape']).Volume()) < 1e-5


def test_bull_diagonal_exact_projection_volume_and_step(tmp_path):
    result = build_sweep(Tool(kind='bull'), Path(kind='diagonal', length=12, drop=3))
    # Independent integral of the convex cutter's projected boundary area.
    assert result['volume'] == pytest.approx(1066.90248232956, abs=1e-5)
    target = tmp_path / 'bull_diagonal.step'
    cq.exporters.export(result['shape'], str(target))
    imported = cq.importers.importStep(str(target)).val()
    assert imported.isValid()
    assert imported.Volume() == pytest.approx(result['volume'], abs=1e-5)


def test_bull_diagonal_small_drop_fails_safely():
    with pytest.raises(RuntimeError, match='未使用采样替代'):
        build_sweep(Tool(kind='bull'), Path(kind='diagonal', length=6, drop=.01))


@pytest.mark.parametrize('tool', [Tool(kind='ball', height=4)])
def test_unimplemented_diagonal_fails_instead_of_sampling(tool):
    with pytest.raises(NotImplementedError, match='连续 BRep'):
        build_sweep(tool, Path(kind='diagonal', length=6, drop=3), 2)


def test_projected_and_actual_helix_are_distinct():
    actual = Path(kind='helix', radius=8, turns=1, drop=3)
    projected = Path(kind='helix', radius=8, turns=1, drop=3, helix_projected=True)
    assert path_point(actual, 0)[2] == 0
    assert path_point(projected, 0)[2] == -3
    with pytest.raises(NotImplementedError, match='真实螺旋'):
        build_sweep(Tool(), actual, 5)
    b = build_sweep(Tool(), projected, 5)
    assert b['method'] == 'analytic_arc'
    assert b['projected']


def test_short_arc_radius_has_continuous_brep():
    result = build_sweep(Tool(), Path(kind='arc', radius=2, angle_degrees=90), 2)
    assert result['method'] == 'analytic_arc'
    assert result['shape'].isValid()


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('radius', [1, 3, 8])
@pytest.mark.parametrize('angle', [270, -270, 360, -360])
def test_large_arc_contains_tool_poses(kind, radius, angle):
    path = Path(kind='arc', radius=radius, angle_degrees=angle)
    result = build_sweep(Tool(kind=kind), path)
    assert result['shape'].isValid()
    assert result['solid_count'] == 1
    # Test interior points, avoiding coincident-face Boolean comparison.
    for frac in (.13, .41, .77):
        x, y, z = path_point(path, frac)
        for dx, dy, dz in [(0,0,5), (1,.2,5), (-1,.4,7)]:
            assert result['shape'].isInside(cq.Vector(x+dx, y+dy, z+dz))


@pytest.mark.parametrize('radius', [1, 3, 8])
def test_full_circle_flat_volume(radius):
    result = build_sweep(Tool(kind='flat'), Path(kind='arc', radius=radius, angle_degrees=360))
    expected = math.pi * ((radius + 3)**2 - max(0, radius - 3)**2) * 10
    assert result['volume'] == pytest.approx(expected, rel=1e-7)


def test_full_circle_bull_at_equal_radii_inside_regression():
    result = build_sweep(Tool(kind='bull'), Path(kind='arc', radius=3, angle_degrees=360))
    assert result['shape'].isInside(cq.Vector(1.6841792495, .296681719, 3.8926422))


def test_exact_sweep_caps_only_display_sampling():
    result = build_sweep(Tool(), Path(kind='line', length=400), .001)
    assert result['method'] == 'analytic_line'
    assert len(result['points']) <= 301
    assert result['volume'] == pytest.approx(math.pi * 9 * 10 + 6 * 10 * 400, rel=1e-7)


def test_bad_tool_parameters_rejected():
    with pytest.raises(ValueError):
        make_tool(Tool(kind='bull', radius=2, corner=3))


def test_step_export_reload():
    result = build_sweep(Tool(kind='bull'), Path(kind='arc', radius=8), 4)
    with tempfile.TemporaryDirectory() as tmp:
        destination = os.path.join(tmp, 'sweep.step')
        cq.exporters.export(result['shape'], destination)
        imported = cq.importers.importStep(destination).val()
        assert imported.isValid()
        assert imported.Volume() == pytest.approx(result['volume'], rel=1e-7)
