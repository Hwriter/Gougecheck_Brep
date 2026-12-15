import math

import cadquery as cq
import pytest

from brep_cases import CASES, interference_status, measure


@pytest.mark.parametrize('key', CASES)
def test_gap_touch_and_overlap(key):
    case = CASES[key]
    separated = measure(*case.create(.001))
    assert separated['distance_mm'] == pytest.approx(.001, abs=1e-8)
    assert separated['common_volume_mm3'] == pytest.approx(0, abs=1e-12)
    assert interference_status(separated)[0] == 'separated'
    touching = measure(*case.create(0))
    assert touching['distance_mm'] < 1e-7
    assert touching['common_volume_mm3'] == pytest.approx(0, abs=1e-12)
    assert interference_status(touching)[0] == 'uncertain'
    overlapping = measure(*case.create(-.001))
    assert overlapping['distance_mm'] < 1e-7
    assert overlapping['common_solids'] > 0
    assert overlapping['common_volume_mm3'] > 0
    assert interference_status(overlapping)[0] == 'interference'


def test_analytic_box_and_sphere_volume():
    delta = .001
    box = measure(*CASES['face'].create(-delta))
    assert box['common_volume_mm3'] == pytest.approx(100 * delta, rel=1e-8)
    sphere = measure(*CASES['point'].create(-delta))
    # Equal-radius spheres: two spherical caps of height delta/2.
    expected = math.pi * delta**2 * (15 - delta/2) / 6
    assert sphere['common_volume_mm3'] == pytest.approx(expected, rel=1e-5)


def test_ring_sweep_geometry_and_interference_volume():
    gap = -.001
    plate, swept = CASES['bore_ring_sweep'].create(gap)
    # Radius-1 cylinder, orbit radius 3-gap, swept through a full revolution.
    outer, inner = 4 - gap, 2 - gap
    assert swept.isValid()
    assert swept.Volume() == pytest.approx(math.pi * (outer**2 - inner**2) * 8, rel=1e-8)
    result = measure(plate, swept)
    # Only z=0..6 and radii 4..outer lie in the workpiece.
    expected = math.pi * (outer**2 - 4**2) * 6
    assert result['common_volume_mm3'] == pytest.approx(expected, rel=1e-7)
    assert interference_status(result)[0] == 'interference'


def test_containment_has_zero_distance_and_positive_volume():
    outer = cq.Solid.makeBox(10, 10, 10)
    inner = cq.Solid.makeBox(2, 2, 2, cq.Vector(4, 4, 4))
    result = measure(outer, inner)
    assert result['distance_mm'] < 1e-7
    assert result['common_volume_mm3'] == pytest.approx(8)
    assert result['section_edges'] == 0
    assert interference_status(result)[0] == 'interference'


def test_tiny_penetration_is_not_falsely_declared_clear():
    result = measure(*CASES['face'].create(-1e-7))
    assert interference_status(result)[0] != 'separated'


def test_fuzzy_expands_uncertain_band():
    result = measure(*CASES['face'].create(.001))
    result['fuzzy_mm'] = .002
    assert interference_status(result)[0] == 'uncertain'


def test_invalid_fuzzy_rejected():
    with pytest.raises(ValueError):
        measure(*CASES['point'].create(0), fuzzy=-1)


def test_surface_only_input_is_rejected():
    face = cq.Face.makePlane(5, 5)
    with pytest.raises(ValueError, match='solid'):
        measure(face, cq.Solid.makeBox(5, 5, 5))
