import numpy as np
import cadquery as cq

from engine import LINE, hole_envelope
from projection_envelope import MERGE_ALLOWANCE, _representatives, projected_common
from sweep_engine import Tool


def line(a, b, axis=(0, 0, 1)):
    return {'kind': next(iter(LINE)), 'start': a, 'end': b, 'axis': axis}


def test_merge_covers_segments_even_with_different_endpoints():
    starts = np.array([[0., 0.], [.2, .0004], [0., 1.]])
    ends = np.array([[2., 0.], [1.8, .0004], [2., 1.]])
    assert len(_representatives(starts, ends, MERGE_ALLOWANCE)) == 2


def test_non_circular_projection_preserves_path_and_covers_height():
    motions = [line([-1, -1, 0], [1, -1, 0]),
               line([1, -1, -2], [1, 1, -2]),
               line([1, 1, -1], [-1, 1, -1]),
               line([-1, 1, 0], [-1, -1, 0])]
    envelope = hole_envelope(motions, Tool(kind='flat', radius=.2, height=1))
    center = cq.Solid.makeCylinder(.05, .5, cq.Vector(0, 0, -1))
    _, center_volume = projected_common(envelope, center)
    assert center_volume == 0
    near_edge = cq.Solid.makeCylinder(.05, .5, cq.Vector(0, -1, -1))
    _, edge_volume = projected_common(envelope, near_edge)
    assert edge_volume > 0


def test_tilted_axis_projection():
    motions = [line([0, 0, 0], [0, 2, 0], axis=(1, 0, 0))]
    envelope = hole_envelope(motions, Tool(kind='flat', radius=.25, height=1))
    probe = cq.Solid.makeCylinder(.05, .1, cq.Vector(.5, 1, 0), cq.Vector(1, 0, 0))
    _, volume = projected_common(envelope, probe)
    assert volume > 0


def test_overlapping_piece_intersections_are_unioned():
    motions = [line([0, 0, 0], [2, 0, 0]),
               line([1, -1, 0], [1, 1, 0])]
    envelope = hole_envelope(motions, Tool(kind='flat', radius=.5, height=1))
    probe = cq.Solid.makeCylinder(.1, .5, cq.Vector(1, 0, 0))
    result, volume = projected_common(envelope, probe)
    assert result.isValid()
    assert abs(volume - probe.Volume()) < 1e-7


def test_original_arc_projection():
    motion = {'kind': '\u5706\u5f27', 'start': [2, 0, 1], 'end': [0, 2, -1],
              'center': [0, 0, 1], 'normal': [0, 0, 1], 'radius': 2,
              'angle_degrees': 90, 'axis': [0, 0, 1]}
    envelope = hole_envelope([motion], Tool(kind='flat', radius=.25, height=1))
    probe = cq.Solid.makeCylinder(.05, .2, cq.Vector(2**.5, 2**.5, 0))
    _, volume = projected_common(envelope, probe)
    assert volume > 0
