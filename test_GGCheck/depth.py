"""Conservative-domain 2D penetration-width estimate for axial prismatic overlap."""
import math

import cadquery as cq
import numpy as np
from scipy.optimize import minimize_scalar
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

from engine import _axis_basis, _rigid


def penetration_width(overlap, workpiece, axis):
    """Estimate max distance on projected overlap boundary to a workpiece section.

    Only straight extrusions with planar caps and axial planar/cylindrical sides
    are attempted. Local search is not a certified global interior maximum.
    Returned points are in the input coordinate frame.
    """
    basis = _axis_basis(axis)
    shape = _rigid(overlap, basis.T)
    work = _rigid(workpiece, basis.T)
    box = shape.BoundingBox()
    zmin, zmax = box.zmin, box.zmax
    height = zmax-zmin
    if height < 1e-6:
        raise ValueError('重合体沿刀轴过薄，无法可靠识别投影轮廓')
    tolerance = max(1e-5, height*1e-7)
    caps = []
    for face in shape.Faces():
        surface = BRepAdaptor_Surface(face.wrapped)
        face_box = face.BoundingBox()
        if surface.GetType() == GeomAbs_Plane:
            plane = surface.Plane()
            normal = plane.Axis().Direction()
            az = abs(normal.Z())
            if az > 1-1e-7:
                caps.append((plane.Location().Z(), abs(face.Area()), face))
                continue
            if az > 1e-7:
                raise ValueError('重合体含倾斜面，二维投影暂不支持')
        elif surface.GetType() == GeomAbs_Cylinder:
            if abs(surface.Cylinder().Axis().Direction().Z()) < 1-1e-7:
                raise ValueError('重合体含非轴向圆柱面，二维投影暂不支持')
        else:
            raise ValueError('重合体含其他曲面，二维投影暂不支持')
        if abs(face_box.zmin-zmin) > tolerance or abs(face_box.zmax-zmax) > tolerance:
            raise ValueError('重合体侧面未贯穿轴向范围，二维投影暂不支持')
    bottom = [x for x in caps if abs(x[0]-zmin) <= tolerance and x[1] > 1e-16]
    if not bottom:
        raise ValueError('无法取得完整的重合体端面')
    z = (zmin+zmax)/2
    plane = gp_Pln(gp_Pnt(0, 0, z), gp_Dir(0, 0, 1))
    section = BRepAlgoAPI_Section(work.wrapped, plane, False)
    section.Build()
    if not section.IsDone():
        raise ValueError('无法生成工件截面轮廓')
    contour = cq.Shape.cast(section.Shape())
    if not contour.Edges():
        raise ValueError('工件截面轮廓为空')
    best = (-1., None, None)
    for cap_z, _, face in bottom:
        projected = face.translate((0., 0., z-cap_z))
        for edge in projected.Edges():
            curve = BRepAdaptor_Curve(edge.wrapped)
            first, last = curve.FirstParameter(), curve.LastParameter()
            if not math.isfinite(first) or not math.isfinite(last) or last-first < 1e-12:
                continue
            def distance(parameter, with_point=False):
                point = curve.Value(float(parameter))
                solver = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(point).Vertex(), contour.wrapped)
                solver.Perform()
                if not solver.IsDone() or not solver.NbSolution():
                    raise ValueError('工件轮廓距离计算失败')
                if with_point:
                    q = solver.PointOnShape2(1)
                    return solver.Value(), np.array([point.X(), point.Y(), point.Z()]), np.array([q.X(), q.Y(), q.Z()])
                return solver.Value()
            for i in range(4):
                lo = first+(last-first)*i/4
                hi = first+(last-first)*(i+1)/4
                result = minimize_scalar(lambda t: -distance(t), bounds=(lo, hi), method='bounded',
                                         options={'xatol': 1e-10, 'maxiter': 50})
                for parameter in (lo, hi, result.x):
                    candidate = distance(parameter, True)
                    if candidate[0] > best[0]:
                        best = candidate
    if best[1] is None:
        raise ValueError('重合体投影轮廓为空')
    return {'value': float(best[0]), 'point': (basis @ best[1]).tolist(),
            'boundary_point': (basis @ best[2]).tolist(), 'method': '端面轮廓局部极值估算'}
