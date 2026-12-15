"""Fixed-axis cutter and sampled BRep swept-volume experiment (mm)."""
from dataclasses import dataclass
import math
import time

import cadquery as cq
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
from OCP.gp import gp_Vec, gp_Ax1, gp_Pnt, gp_Dir


@dataclass(frozen=True)
class Tool:
    kind: str = 'flat'
    radius: float = 3.0
    height: float = 10.0
    corner: float = 0.8
    cone_height: float = 3.0


@dataclass(frozen=True)
class Path:
    kind: str = 'line'
    length: float = 12.0
    radius: float = 8.0
    angle_degrees: float = 90.0
    drop: float = 3.0
    turns: float = 1.0
    helix_projected: bool = False


def make_tool(t: Tool):
    """Tip is (0,0,0); the fixed tool axis is +Z, height measured from tip."""
    r, h = t.radius, t.height
    if not all(math.isfinite(v) and v > 0 for v in (r, h)):
        raise ValueError('刀具半径和高度必须为正数')
    if t.kind == 'flat':
        shape = cq.Solid.makeCylinder(r, h)
    elif t.kind == 'point':
        if not 0 < t.cone_height < h:
            raise ValueError('尖头高度必须大于 0 且小于刀具高度')
        shape = (cq.Workplane('XZ').moveTo(0, 0).lineTo(r, t.cone_height)
                 .lineTo(r, h).lineTo(0, h).close().revolve(360, (0, 0), (0, 1)).val())
    elif t.kind in ('ball', 'bull'):
        corner = r if t.kind == 'ball' else t.corner
        if not 0 < corner <= r or h <= corner:
            raise ValueError('圆角半径须大于 0、不超过刀具半径，且刀具高度须大于圆角半径')
        q = corner / math.sqrt(2)
        profile = cq.Workplane('XZ').moveTo(0, 0)
        if r > corner:
            profile = profile.lineTo(r - corner, 0)
        shape = (profile.threePointArc((r - corner + q, corner - q), (r, corner))
                 .lineTo(r, h).lineTo(0, h).close().revolve(360, (0, 0), (0, 1)).val())
    else:
        raise ValueError('未知刀具类型')
    if not shape.isValid() or shape.Volume() <= 0:
        raise RuntimeError('刀具 BRep 构造失败')
    return shape


def path_point(p: Path, t: float):
    if p.kind == 'line':
        return (p.length * t, 0., 0.)
    if p.kind == 'diagonal':
        return (p.length * t, 0., -p.drop * t)
    if p.kind == 'arc':
        angle = math.radians(p.angle_degrees) * t
        return (p.radius * math.sin(angle), p.radius * (1 - math.cos(angle)), 0.)
    if p.kind == 'helix':
        angle = 2 * math.pi * p.turns * t
        z = -p.drop if p.helix_projected else -p.drop * t
        return (p.radius * math.sin(angle), p.radius * (1 - math.cos(angle)), z)
    raise ValueError('未知刀路类型')


def path_length(p: Path):
    if p.kind in ('line', 'diagonal'):
        if not math.isfinite(p.length) or p.length <= 0:
            raise ValueError('水平长度必须为正数')
        if p.kind == 'diagonal' and (not math.isfinite(p.drop) or p.drop < 0):
            raise ValueError('下降量必须为非负数')
        return math.hypot(p.length, p.drop if p.kind == 'diagonal' else 0)
    if p.kind in ('arc', 'helix'):
        if not math.isfinite(p.radius) or p.radius <= 0:
            raise ValueError('圆弧半径必须为正数')
        if p.kind == 'arc':
            if not math.isfinite(p.angle_degrees) or not 0 < abs(p.angle_degrees) <= 360:
                raise ValueError('圆弧角度绝对值必须大于 0 且不超过 360°')
            return p.radius * abs(math.radians(p.angle_degrees))
        if not math.isfinite(p.turns) or p.turns <= 0 or not math.isfinite(p.drop) or p.drop < 0:
            raise ValueError('螺旋圈数必须为正数且下降量不得为负数')
        return math.hypot(2 * math.pi * p.radius * p.turns, 0 if p.helix_projected else p.drop)
    raise ValueError('未知刀路类型')


def sample_path(p: Path, step: float, limit: int = 300):
    length = path_length(p)
    if not math.isfinite(step) or step <= 0:
        raise ValueError('采样步长必须为正数')
    n = max(1, math.ceil(length / step))
    if n > limit:
        raise ValueError(f'需要 {n + 1} 个刀位，超过 {limit + 1} 的安全上限；请增大采样步长')
    return [path_point(p, i / n) for i in range(n + 1)], length / n


def _meridian(t: Tool, plane: str, offset=0.):
    """Central axial section of the rotational cutter, in local plane coords."""
    r, h = t.radius, t.height
    w = cq.Workplane(plane)
    if t.kind == 'flat':
        return (w.moveTo(offset-r, 0).lineTo(offset+r, 0).lineTo(offset+r, h)
                .lineTo(offset-r, h).close())
    if t.kind == 'point':
        return (w.moveTo(offset, 0).lineTo(offset+r, t.cone_height).lineTo(offset+r, h)
                .lineTo(offset-r, h).lineTo(offset-r, t.cone_height).close())
    c = r if t.kind == 'ball' else t.corner
    q = c / math.sqrt(2)
    w = w.moveTo(offset-(r-c), 0)
    if r > c:
        w = w.lineTo(offset+r-c, 0)
    return (w.threePointArc((offset+r-c+q, c-q), (offset+r, c))
            .lineTo(offset+r, h).lineTo(offset-r, h).lineTo(offset-r, c)
            .threePointArc((offset-r+c-q, c-q), (offset-r+c, 0)).close())


def _exact_planar_sweep(t: Tool, p: Path, tool):
    """Exact fixed-axis sweep for a horizontal line or suitable circular arc."""
    if p.kind == 'line':
        middle = _meridian(t, 'YZ').extrude(p.length).val()
        method = 'analytic_line'
    else:
        degrees = p.angle_degrees if p.kind == 'arc' else min(360., 360. * p.turns)
        if p.radius > t.radius:
            sectors = [_meridian(t, 'XZ', p.radius).revolve(abs(degrees), (0, 0), (0, 1)).val()]
        else:
            # When the meridian crosses the revolution axis, a single OCCT
            # revolve can self-intersect. Split the planar section at x=0;
            # revolve both exact BRep faces, preserving both sides of the tool.
            profile = cq.Face.makeFromWires(_meridian(t, 'XZ', p.radius).val())
            extent = p.radius + t.radius + 1
            sectors = []
            for left, right in ((-extent, 0), (0, extent)):
                if abs(degrees) == 360 and right == 0:
                    # On a full revolution, the positive radial half already
                    # covers the revolved negative half of this symmetric tool.
                    continue
                wire = (cq.Workplane('XZ').moveTo(left, -1).lineTo(right, -1)
                        .lineTo(right, t.height + 1).lineTo(left, t.height + 1).close().val())
                clipped = profile.intersect(cq.Face.makeFromWires(wire))
                for face in clipped.Faces():
                    if face.Area() <= 1e-14:
                        continue
                    revolved = BRepPrimAPI_MakeRevol(face.wrapped,
                        gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), math.radians(abs(degrees)), True)
                    sectors.append(cq.Shape.cast(revolved.Shape()))
            if not sectors:
                raise RuntimeError('圆弧轴截面分割失败')
        # OCCT interprets negative revolve angles as the complementary arc.
        sectors = [s.rotate((0, 0, 0), (0, 0, 1), -90 + min(0., degrees))
                   .translate((0, p.radius, 0)) for s in sectors]
        middle = sectors[0].fuse(*sectors[1:]) if len(sectors) > 1 else sectors[0]
        method = 'analytic_arc'
    start, end = path_point(p, 0.), path_point(p, 1.)
    if p.kind == 'helix':
        middle = middle.translate((0, 0, -p.drop))
    # The full-circle revolution already contains every pose; adding a
    # coincident pose can damage solid classification in OCCT.
    result = middle if p.kind != 'line' and abs(degrees) == 360 else middle.fuse(tool.translate(start), tool.translate(end))
    if not result.isValid() or result.Volume() <= 0:
        raise RuntimeError('连续扫掠结果 BRep 无效')
    return result, method


def _exact_diagonal_polytool(t: Tool, p: Path, tool):
    """Fixed-axis cylinder/cone sweep; split surfaces at motion silhouettes."""
    if t.kind not in ('flat', 'point'):
        return None
    r, h, ch = t.radius, t.height, t.cone_height
    zbase = ch if t.kind == 'point' else 0.
    motion = gp_Vec(p.length, 0., -p.drop)
    faces = []
    # Split cylindrical surface at x=0: dot(motion, normal) changes sign.
    for start in (90., 270.):
        sector = (cq.Solid.makeCylinder(r, h - zbase, cq.Vector(0, 0, zbase), angleDegrees=180)
                  .rotate((0, 0, 0), (0, 0, 1), start))
        faces.extend(f for f in sector.Faces() if f.geomType() == 'CYLINDER')
    if t.kind == 'point':
        # Cone outward normal is proportional to (ch*cos(theta), ch*sin(theta), -r).
        ratio = -p.drop * r / (p.length * ch)
        if -1 < ratio < 1:
            angle = math.degrees(math.acos(ratio))
            sectors = [(-angle, 2 * angle), (angle, 360 - 2 * angle)]
        else:
            sectors = [(0., 360.)]
        for start, span in sectors:
            sector = (cq.Solid.makeCone(0, r, ch, angleDegrees=span)
                      .rotate((0, 0, 0), (0, 0, 1), start))
            faces.extend(f for f in sector.Faces() if f.geomType() == 'CONE')
    faces.extend(f for f in tool.Faces() if f.geomType() == 'PLANE')
    bodies = []
    for face in faces:
        prism = cq.Shape.cast(BRepPrimAPI_MakePrism(face.wrapped, motion).Shape())
        if abs(prism.Volume()) <= 1e-12:
            continue
        if not prism.isValid():
            raise RuntimeError('斜线扫掠面生成了无效 BRep')
        bodies.append(prism)
    result = tool.fuse(tool.translate(path_point(p, 1.)), *bodies)
    if not result.isValid() or result.Volume() <= 0:
        raise RuntimeError('斜线连续扫掠 BRep 无效')
    return result, 'analytic_diagonal'


def _exact_diagonal_roundtool(t: Tool, p: Path, tool):
    """Sweep a sufficiently tall ball cutter as sphere plus cylinder."""
    if t.kind not in ('ball', 'bull'):
        return None
    c = t.radius if t.kind == 'ball' else t.corner
    if p.drop == 0:
        return _exact_planar_sweep(t, Path(kind='line', length=p.length), tool)
    if t.kind != 'ball' or t.height < 2 * c:
        return None
    shaft_tool = Tool(kind='flat', radius=t.radius, height=t.height - c)
    shaft = make_tool(shaft_tool)
    swept_shaft, _ = _exact_diagonal_polytool(shaft_tool, p, shaft)
    swept_shaft = swept_shaft.translate((0, 0, c))
    motion = cq.Vector(p.length, 0, -p.drop)
    center = cq.Vector(0, 0, c)
    cylinder = cq.Solid.makeCylinder(c, motion.Length, center, motion.normalized())
    sphere = cq.Solid.makeSphere(c, center, angleDegrees1=-90, angleDegrees2=90)
    rounded = cylinder.fuse(sphere, sphere.translate(motion))
    if not rounded.isValid() or rounded.Volume() <= 0:
        raise RuntimeError('圆角部分连续扫掠 BRep 无效')
    result = swept_shaft.fuse(rounded)
    if not result.isValid() or result.Volume() <= 0:
        raise RuntimeError('球头/圆鼻斜线连续扫掠 BRep 无效')
    return result, 'analytic_diagonal_round'


def build_sweep(t: Tool, p: Path, step: float = 1.0, progress=lambda *_: None, cancelled=lambda: False):
    """Construct continuous BRep sweeps only; reject unimplemented envelopes.

    ``step`` is retained for API compatibility and is not used to create the
    sweep. The points returned for visualization are a display-only polyline.
    """
    started = time.perf_counter()
    tool = make_tool(t)
    length = path_length(p)
    if p.kind == 'helix' and not p.helix_projected:
        raise NotImplementedError('真实螺旋的连续 BRep 包络尚未实现；可选择投影到最低高度。')
    # The path polyline is for rendering only; it is never used for the BRep.
    points, segment = sample_path(p, length / 200)
    exact = None
    construction = {}
    if p.kind in ('line', 'arc') or (p.kind == 'helix' and p.helix_projected):
        exact = _exact_planar_sweep(t, p, tool)
    elif p.kind == 'diagonal':
        exact = _exact_diagonal_polytool(t, p, tool)
        if exact is None:
            exact = _exact_diagonal_roundtool(t, p, tool)
        if exact is None and t.kind == 'bull':
            if abs(t.radius - t.corner) <= 1e-8:
                equivalent_ball = Tool(kind='ball', radius=t.radius, height=t.height)
                exact = _exact_diagonal_roundtool(equivalent_ball, p, tool)
            else:
                from bull_diagonal import build_bull_diagonal
                exact = build_bull_diagonal(t, p, tool, construction)
    if exact is None:
        raise NotImplementedError('该刀具的斜向连续 BRep 包络尚未实现；本程序不使用离散刀位近似。')
    result, method = exact
    return {'shape': result, 'tool': tool, 'points': points,
            'segment_length': segment, 'distance_bound': None if method == 'analytic_diagonal_bull' else 0., 'method': method,
            'seconds': time.perf_counter() - started,
            'volume': result.Volume(), 'solid_count': len(result.Solids()),
            'tool_volume': tool.Volume(), 'projected': p.kind == 'helix' and p.helix_projected,
            'construction': construction}
