"""BRep interference for saved NX CLSF paths, lengths in mm."""
import math
import sys
from collections import OrderedDict
from pathlib import Path
import numpy as np
import cadquery as cq
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'test_path_class'))
sys.path.insert(0, str(ROOT / 'test_brep_swep'))
from classify import classify_clsf, read_text
from visual import frame
from sweep_engine import Tool, Path as SweepPath, build_sweep, make_tool

LINE = {'\u6c34\u5e73\u76f4\u7ebf', '\u5782\u76f4\u76f4\u7ebf', '\u659c\u5411\u76f4\u7ebf'}


def merge_lines(motions, tol=1e-7):
    """Only merge successive, same direction, collinear motions."""
    output = []
    for index, item in enumerate(motions):
        m = dict(item)
        m['source_lines'] = [item.get('line')]
        m['source_motion_indices'] = [index]
        if output and m.get('kind') in LINE and output[-1].get('kind') in LINE and m.get('rapid') == output[-1].get('rapid'):
            last = output[-1]
            a, b, c, d = (np.asarray(p, dtype=float) for p in (last['start'], last['end'], m['start'], m['end']))
            u, v = b-a, d-c
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu > tol and nv > tol and np.linalg.norm(np.asarray(last.get('axis',[0,0,1]),float)-np.asarray(m.get('axis',[0,0,1]),float)) <= 1e-7 and np.linalg.norm(b-c) <= tol and np.dot(u,v)>0 and np.linalg.norm(np.cross(u,v))/(nu*nv) <= 1e-10 and np.linalg.norm(np.cross(d-a,u))/nu <= tol:
                last['end'] = m['end']
                last['source_lines'].extend(m['source_lines'])
                last['source_motion_indices'].extend(m['source_motion_indices'])
                continue
        output.append(m)
    return output


def cutter_tool(meta):
    d = meta.get('tool_dimensions') or {}
    if d.get('cutter_type') == 2:
        try:
            radius = float(d['diameter']) / 2
            height = float(d['length'])
            point_angle = float(d['point_angle'])
            corner = float(d.get('lower_radius', 0))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('钻头尺寸或顶角缺失：%s' % exc) from exc
        if d.get('cutter_subtype') != 0 or not all(math.isfinite(x) for x in (radius, height, point_angle, corner)) or radius <= 0 or height <= 0 or not 0 < point_angle < 180 or abs(corner) > 1e-8:
            raise ValueError('钻头类型或参数未支持')
        cone_height = radius / math.tan(math.radians(point_angle / 2.))
        if cone_height >= height:
            raise ValueError('钻尖高度不小于刀具长度')
        return Tool(kind='point', radius=radius, height=height, cone_height=cone_height)
    if d.get('cutter_type') != 1:
        raise ValueError('当前刀具类型没有可确认的铣刀几何参数：%s' % d.get('cutter_type'))
    try:
        radius = float(d['diameter']) / 2
        height = float(d['length'])
        taper = float(d.get('taper_angle', 0))
        angle = float(d.get('tip_angle', 0))
        corner = float(d.get('lower_radius', 0))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('刀具尺寸不完整或无效：%s' % exc) from exc
    if not all(math.isfinite(x) for x in (radius, height, taper, angle, corner)) or radius <= 0 or height <= 0:
        raise ValueError('刀具尺寸无效')
    if abs(taper) > 1e-8:
        raise ValueError('锥度刀身的扫掠尚未实现')
    if corner < -1e-8 or corner > radius + 1e-8:
        raise ValueError('刀具圆角半径超出范围')
    if corner > 1e-8:
        if abs(angle) > 1e-8:
            raise ValueError('圆鼻刀含非零刀尖角 %g°，该实际轮廓和扫掠尚未支持' % angle)
        return Tool(kind='ball' if abs(corner-radius) <= 1e-7 else 'bull', radius=radius, height=height, corner=corner)
    if abs(angle) > 1e-8:
        if not 0 < angle < 90:
            raise ValueError('刀尖角超出支持范围：%g°' % angle)
        cone_height = radius * math.tan(math.radians(angle))
        if cone_height >= height:
            raise ValueError('刀尖高度不小于刀具长度')
        return Tool(kind='point', radius=radius, height=height, cone_height=cone_height)
    return Tool(kind='flat', radius=radius, height=height)


def build_line(m, tool, projected=False):
    start=np.asarray(m['start'],float); end=np.asarray(m['end'],float)
    if np.linalg.norm(np.asarray(m.get('axis',[0,0,1]))-[0,0,1])>1e-7:
        raise ValueError('Only fixed +Z tool axis is supported')
    delta=end-start; xy=math.hypot(delta[0],delta[1]); dz=delta[2]
    if projected:
        # For a flat tool, extending its vertical cylinder covers every true pose.
        zmin=min(start[2],end[2]); height=tool.height+abs(dz)
        t=Tool(kind='flat',radius=tool.radius,height=height)
        base=np.array([start[0],start[1],zmin]);
        if xy < 1e-10: return make_tool(t).translate(tuple(base))
        sh=build_sweep(t,SweepPath(kind='line',length=xy))['shape']
    elif xy < 1e-10:
        bottom = make_tool(tool)
        shoulder = (tool.cone_height if tool.kind == 'point' else
                    tool.radius if tool.kind == 'ball' else
                    tool.corner if tool.kind == 'bull' else 0.)
        shaft = cq.Solid.makeCylinder(tool.radius, tool.height + abs(dz) - shoulder,
                                      cq.Vector(0, 0, shoulder))
        shape = bottom.fuse(shaft) if shoulder > 0 else shaft
        if not shape.isValid(): raise ValueError('轴向扫掠体无效')
        return shape.translate((start[0],start[1],min(start[2],end[2])))
    else:
        # Existing diagonal implementation sweeps downwards. Reverse upward moves.
        if dz>0: start,end=end,start; delta=end-start; dz=delta[2]
        base=start
        kind='line' if abs(dz)<1e-10 else 'diagonal'
        sh=build_sweep(tool,SweepPath(kind=kind,length=xy,drop=max(0.,-dz)))['shape']
    angle=math.degrees(math.atan2(delta[1],delta[0]))
    return sh.rotate((0,0,0),(0,0,1),angle).translate(tuple(base))


def build_arc(m, tool, projected=False):
    if np.linalg.norm(np.asarray(m.get('axis',[0,0,1]))-[0,0,1])>1e-7:
        raise ValueError('Only fixed +Z tool axis is supported')
    start=np.asarray(m['start'],float); end=np.asarray(m['end'],float); center=np.asarray(m['center'],float)
    normal=np.asarray(m['normal'],float)
    if abs(abs(normal[2])-1)>1e-7: raise ValueError('Only horizontal circular arcs are supported')
    dz=end[2]-start[2]
    if abs(dz)>1e-7 and not projected: raise ValueError('True helical sweep is not implemented')
    t=Tool(kind='flat',radius=tool.radius,height=tool.height+abs(dz)) if projected else tool
    degrees=float(m['angle_degrees']) * (1 if normal[2]>0 else -1)
    degrees=max(-360.,min(360.,degrees))
    sh=build_sweep(t,SweepPath(kind='arc',radius=float(m['radius']),angle_degrees=degrees))['shape']
    angle=math.degrees(math.atan2(start[1]-center[1],start[0]-center[0]))+90
    base=(start[0],start[1],min(start[2],end[2]) if projected else start[2])
    return sh.rotate((0,0,0),(0,0,1),angle).translate(base)


def _axis_basis(axis):
    z=np.asarray(axis,dtype=float); n=np.linalg.norm(z)
    if n<1e-12: raise ValueError('Invalid tool axis')
    z=z/n
    ref=np.array([1.,0.,0.]) if abs(z[0])<0.9 else np.array([0.,1.,0.])
    x=np.cross(ref,z); x=x/np.linalg.norm(x); y=np.cross(z,x)
    return np.column_stack((x,y,z))


def _rigid(shape, rotation, origin=(0,0,0)):
    from OCP.gp import gp_Trsf
    tr=gp_Trsf()
    tr.SetValues(*[float(x) for row in range(3) for x in (*rotation[row],origin[row])])
    return shape.moved(cq.Location(tr))


def sweep_motion(m, tool, projected=False):
    basis=_axis_basis(m.get('axis',[0,0,1])); local=dict(m)
    for key in ('start','end','center','normal'):
        if m.get(key) is not None: local[key]=(basis.T @ np.asarray(m[key],float)).tolist()
    local['axis']=[0,0,1]
    sh=build_line(local,tool,projected) if m['kind'] in LINE else build_arc(local,tool,projected)
    return _rigid(sh,basis)


class SweepCache:
    """Reuse equal local sweeps under translation; never cache interference results."""
    def __init__(self, max_entries=512):
        self.max_entries = max_entries
        self._entries = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _signature(m, tool, projected):
        start = np.asarray(m['start'], dtype=float)
        end = np.asarray(m['end'], dtype=float)
        axis = np.asarray(m.get('axis', [0, 0, 1]), dtype=float)
        if start.shape != (3,) or end.shape != (3,) or axis.shape != (3,):
            raise ValueError('刀路坐标或刀轴无效')
        vectors = [start, end, axis]
        key = [tool, bool(projected), m['kind'], tuple(axis), tuple(end-start)]
        if m['kind'] not in LINE:
            center = np.asarray(m['center'], dtype=float)
            normal = np.asarray(m['normal'], dtype=float)
            if center.shape != (3,) or normal.shape != (3,):
                raise ValueError('圆弧中心或法向无效')
            vectors.extend((center, normal))
            radius, angle = float(m['radius']), float(m['angle_degrees'])
            if not math.isfinite(radius) or not math.isfinite(angle):
                raise ValueError('圆弧参数无效')
            key.extend((tuple(center-start), tuple(normal), radius, angle))
        if not all(np.isfinite(vector).all() for vector in vectors):
            raise ValueError('刀路坐标或刀轴无效')
        return tuple(key), start

    def sweep(self, motion, tool, projected=False):
        key, start = self._signature(motion, tool, projected)
        entry = self._entries.get(key)
        if entry is not None:
            self.hits += 1
            self._entries.move_to_end(key)
            original_start, shape = entry
            return _rigid(shape, np.eye(3), start-original_start)
        self.misses += 1
        shape = sweep_motion(motion, tool, projected)
        if self.max_entries > 0:
            self._entries[key] = (start.copy(), shape)
            if len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        return shape


def hole_envelope_legacy(motions, tool):
    """One conservative annular projection for all cutting paths in an operation."""
    active=[m for m in motions if not m.get('rapid')]
    if not active: raise ValueError('No cutting motions')
    axes=[np.asarray(m.get('axis',[0,0,1]),float) for m in active]
    basis=_axis_basis(axes[0]); axis=basis[:,2]
    if any(np.linalg.norm(a/np.linalg.norm(a)-axis)>1e-7 for a in axes):
        raise ValueError('Tool axis changes within this operation')
    if any(m.get('start') is None or m.get('end') is None for m in active):
        raise ValueError('Operation contains motion without endpoints')
    pts=[basis.T@np.asarray(m[k],float) for m in active for k in ('start','end')]
    center=np.mean([v[:2] for v in pts],axis=0)
    zmin=min(v[2] for v in pts); zmax=max(v[2] for v in pts)
    rmin=float('inf'); rmax=0.
    for m in active:
        a=basis.T@np.asarray(m['start'],float); b=basis.T@np.asarray(m['end'],float)
        if m['kind'] in LINE:
            p=a[:2]-center; v=b[:2]-a[:2]; vv=np.dot(v,v)
            t=max(0.,min(1.,-np.dot(p,v)/vv)) if vv>1e-24 else 0.
            rmin=min(rmin,np.linalg.norm(p+t*v)); rmax=max(rmax,np.linalg.norm(p),np.linalg.norm(b[:2]-center))
        elif m.get('center') is not None and m.get('radius'):
            n=basis.T@np.asarray(m['normal'],float)
            if abs(abs(n[2])-1)>1e-7: raise ValueError('Nonplanar arc relative to tool axis')
            c=(basis.T@np.asarray(m['center'],float))[:2]; distance=np.linalg.norm(c-center); r=float(m['radius'])
            rmin=min(rmin,abs(distance-r)); rmax=max(rmax,distance+r)
        else: raise ValueError('Unsupported motion in hole operation')
    outer=rmax+tool.radius; inner=max(0.,rmin-tool.radius)
    height=tool.height+zmax-zmin
    body=cq.Solid.makeCylinder(outer,height,cq.Vector(center[0],center[1],zmin))
    if inner>1e-8:
        hole=cq.Solid.makeCylinder(inner,height+2,cq.Vector(center[0],center[1],zmin-1))
        body=body.cut(hole)
    if not body.isValid(): raise ValueError('Invalid projected envelope')
    return _rigid(body,basis)


def hole_envelope(motions, tool):
    from projection_envelope import make_projected_envelope
    return make_projected_envelope(motions, tool)


def transformed(shape, msys):
    rotation, origin=frame(msys)
    return _rigid(shape, rotation, origin)


def common(shape, workpiece):
    op=BRepAlgoAPI_Common(shape.wrapped,workpiece.wrapped); op.Build()
    if not op.IsDone(): raise RuntimeError('OCCT common failed')
    result=cq.Shape.cast(op.Shape())
    return result, sum(abs(x.Volume()) for x in result.Solids())


def read_operation(folder, meta):
    result=classify_clsf(read_text(Path(folder)/meta['file']))
    return result
