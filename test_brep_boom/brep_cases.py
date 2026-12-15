"""Analytic BRep fixtures and OCCT measurements; lengths in millimetres."""
from dataclasses import dataclass
import math
import time

import cadquery as cq
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Section
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_VERTEX
from OCP.TopExp import TopExp_Explorer
from OCP.Precision import Precision
from OCP.BRep import BRep_Tool
from OCP.TopoDS import TopoDS


@dataclass(frozen=True)
class Case:
    name: str
    description: str
    create: object


def boxes(gap):
    return (cq.Solid.makeBox(10, 10, 10),
            cq.Solid.makeBox(10, 10, 10, cq.Vector(10 + gap, 0, 0)))


def spheres(gap):
    # CadQuery's default sphere is a hemisphere; request the complete sphere.
    return (cq.Solid.makeSphere(5, angleDegrees1=-90, angleDegrees2=90),
            cq.Solid.makeSphere(5, cq.Vector(10 + gap, 0, 0), angleDegrees1=-90, angleDegrees2=90))


def cylinders(gap):
    return (cq.Solid.makeCylinder(4, 12),
            cq.Solid.makeCylinder(4, 12, cq.Vector(8 + gap, 0, 0)))


def _bored_workpiece():
    plate = cq.Solid.makeBox(40, 30, 6, cq.Vector(-20, -15, 0))
    hole = cq.Solid.makeCylinder(4, 8, cq.Vector(0, 0, -1))
    second_hole = cq.Solid.makeCylinder(3, 8, cq.Vector(-12, 0, -1))
    notch = cq.Solid.makeBox(7, 5, 8, cq.Vector(13, -2.5, -1))
    return plate.cut(hole).cut(second_hole).cut(notch)


def bore(gap):
    # The probe is inside a hole, tangent to its inner cylindrical wall at gap=0.
    plate = _bored_workpiece()
    probe = cq.Solid.makeCylinder(2, 8, cq.Vector(2 - gap, 0, -1))
    return plate, probe


def bore_ring_sweep(gap):
    """Exact swept set of an upright cylinder translated around a circular path.

    A radius-1 vertical cylinder follows a radius-(3-gap) circle in XY,
    keeping its axis parallel to Z. Its full-revolution union is the annular
    cylinder [path_radius - 1, path_radius + 1] at z=-1..7. Construct that
    exact BRep with analytic cylindrical faces, without sampling path poses.
    """
    tool_radius = 1.0
    orbit_radius = 3.0 - gap
    if orbit_radius <= tool_radius:
        raise ValueError('orbit radius must exceed cylinder radius')
    orbit = cq.Edge.makeCircle(orbit_radius, cq.Vector(0, 0, 0), cq.Vector(0, 0, 1))
    radius = orbit.radius()
    outer = cq.Solid.makeCylinder(radius + tool_radius, 8, cq.Vector(0, 0, -1))
    inner = cq.Solid.makeCylinder(radius - tool_radius, 8, cq.Vector(0, 0, -1))
    return _bored_workpiece(), outer.cut(inner)


CASES = {
    'face': Case('平面共面 · 方体', '两个平面相对；零间隙时面接触。', boxes),
    'point': Case('球面 · 点相切', '两个完整球面外切；交叠为微小球冠。', spheres),
    'line': Case('圆柱面 · 线相切', '平行圆柱外切；沿轴向形成接触线。', cylinders),
    'bore': Case('多孔带缺口工件 · 内壁相切', '圆柱探针位于孔内，与孔壁内切；工件还有第二个孔和侧缺口。', bore),
    'bore_ring_sweep': Case('多孔工件 · 圆柱环形扫掠体', '半径 1 mm 的竖直圆柱，中心沿孔内圆周运动一圈；显示完整环形扫掠体，辅助路径不显示。滑条控制扫掠外缘与孔壁的间隙。', bore_ring_sweep),
}


def _count(shape, kind):
    exp = TopExp_Explorer(shape, kind)
    count = 0
    while exp.More():
        count += 1
        exp.Next()
    return count


def _max_tolerance(shape):
    values = []
    for kind, cast in ((TopAbs_VERTEX, TopoDS.Vertex_s), (TopAbs_EDGE, TopoDS.Edge_s), (TopAbs_FACE, TopoDS.Face_s)):
        exp = TopExp_Explorer(shape, kind)
        while exp.More():
            values.append(BRep_Tool.Tolerance_s(cast(exp.Current())))
            exp.Next()
    return max(values, default=0.)


def interference_status(result):
    """Classify observed volume interference without guessing at tangencies.

    Distances at or below the input/kernel tolerance plus fuzzy cannot safely
    distinguish contact, a tiny gap and an unresolved penetration.
    """
    if result['common_solids'] > 0 and result['common_volume_mm3'] > 0:
        return 'interference', '是：检出正体积重叠'
    margin = max(result['kernel_confusion_mm'], *result['shape_tolerance_mm']) + result['fuzzy_mm']
    if result['distance_mm'] > margin:
        return 'separated', '否：两个物体明确分离'
    return 'uncertain', '不确定：相切或处于容差范围，无法排除极小穿透'


def measure(a, b, fuzzy=0.0):
    """Return raw distance, solid common, section topology and diagnostics.

    A zero minimum distance does not distinguish touching from overlapping or
    containment. Common and section are independent BRep kernel operations;
    failure must never be interpreted as no interference.
    """
    if fuzzy < 0 or not math.isfinite(fuzzy):
        raise ValueError('fuzzy must be finite and non-negative')
    if not a.isValid() or not b.isValid():
        raise ValueError('invalid input BRep')
    if not _count(a.wrapped, TopAbs_SOLID) or not _count(b.wrapped, TopAbs_SOLID):
        raise ValueError('both inputs must contain at least one solid')
    start = time.perf_counter()
    dist = BRepExtrema_DistShapeShape(a.wrapped, b.wrapped)
    dist.Perform()
    if not dist.IsDone() or dist.NbSolution() == 0:
        raise RuntimeError('BRepExtrema distance failed')
    p, q = dist.PointOnShape1(1), dist.PointOnShape2(1)
    common = BRepAlgoAPI_Common(a.wrapped, b.wrapped)
    common.SetFuzzyValue(fuzzy)
    common.Build()
    if not common.IsDone():
        raise RuntimeError('BRep common failed')
    overlap = cq.Shape.cast(common.Shape())
    if not overlap.isValid():
        raise RuntimeError('BRep common returned invalid shape')
    section = BRepAlgoAPI_Section(a.wrapped, b.wrapped, False)
    section.SetFuzzyValue(fuzzy)
    section.Build()
    if not section.IsDone():
        raise RuntimeError('BRep section failed')
    boundary = section.Shape()
    return {
        'distance_mm': float(dist.Value()),
        'point_a': (p.X(), p.Y(), p.Z()), 'point_b': (q.X(), q.Y(), q.Z()),
        'common_volume_mm3': float(overlap.Volume()),
        'common_solids': _count(common.Shape(), TopAbs_SOLID),
        'common_faces': _count(common.Shape(), TopAbs_FACE),
        'common_edges': _count(common.Shape(), TopAbs_EDGE),
        'common_vertices': _count(common.Shape(), TopAbs_VERTEX),
        'section_edges': _count(boundary, TopAbs_EDGE),
        'section_vertices': _count(boundary, TopAbs_VERTEX),
        'fuzzy_mm': fuzzy, 'kernel_confusion_mm': Precision.Confusion_s(),
        'shape_tolerance_mm': (_max_tolerance(a.wrapped), _max_tolerance(b.wrapped)),
        'seconds': time.perf_counter() - start,
        'common_shape': overlap,
    }
