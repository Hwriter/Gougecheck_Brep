"""Conservative BRep envelope of the original tool-axis projected motions."""
import math

import cadquery as cq
import numpy as np


# Merge only when both segment endpoints lie within this distance of a
# representative segment. Inflating its cutter radius by the same amount
# guarantees coverage of the entire original segment (distance is convex).
MERGE_ALLOWANCE = 0.0005  # mm


def _representatives(starts, ends, allowance):
    if not len(starts):
        return []
    delta = ends - starts
    length2 = np.einsum('ij,ij->i', delta, delta)
    covered = np.zeros(len(starts), dtype=bool)
    result = []
    for i in np.argsort(-length2):
        if covered[i]:
            continue
        result.append(int(i))
        if length2[i] > 1e-24:
            ta = np.clip(((starts - starts[i]) @ delta[i]) / length2[i], 0, 1)
            tb = np.clip(((ends - starts[i]) @ delta[i]) / length2[i], 0, 1)
            da = np.linalg.norm(starts - (starts[i] + ta[:, None] * delta[i]), axis=1)
            db = np.linalg.norm(ends - (starts[i] + tb[:, None] * delta[i]), axis=1)
        else:
            da = np.linalg.norm(starts - starts[i], axis=1)
            db = np.linalg.norm(ends - starts[i], axis=1)
        covered |= (da <= allowance) & (db <= allowance)
        covered[i] = True
    return result


def _capsule(start, end, radius, zmin, height):
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length <= 1e-10:
        return cq.Solid.makeCylinder(radius, height, cq.Vector(float(start[0]), float(start[1]), zmin))
    wire = (cq.Workplane('XY').moveTo(0, -radius).lineTo(length, -radius)
            .threePointArc((length + radius, 0), (length, radius))
            .lineTo(0, radius).threePointArc((-radius, 0), (0, -radius))
            .close().val())
    solid = cq.Solid.extrudeLinear(wire, [], cq.Vector(0, 0, height))
    angle = math.degrees(math.atan2(delta[1], delta[0]))
    return solid.rotate((0, 0, 0), (0, 0, 1), angle).translate((float(start[0]), float(start[1]), zmin))


def make_projected_envelope(motions, tool):
    # Imports here avoid a module cycle: engine also provides the legacy sweep.
    from engine import LINE, _axis_basis, _rigid, build_arc
    from sweep_engine import Tool

    active = [m for m in motions if not m.get('rapid')]
    if not active:
        raise ValueError('No cutting motions')
    basis = _axis_basis(active[0].get('axis', [0, 0, 1]))
    local = []
    for motion in active:
        axis = np.asarray(motion.get('axis', [0, 0, 1]), dtype=float)
        if not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-12 or np.linalg.norm(axis / np.linalg.norm(axis) - basis[:, 2]) > 1e-7:
            raise ValueError('Tool axis changes within this operation')
        item = dict(motion)
        for key in ('start', 'end', 'center', 'normal'):
            if motion.get(key) is not None:
                item[key] = (basis.T @ np.asarray(motion[key], dtype=float)).tolist()
        if item.get('start') is None or item.get('end') is None:
            raise ValueError('Operation contains motion without endpoints')
        item['axis'] = [0, 0, 1]
        local.append(item)
    points = np.asarray([m[k] for m in local for k in ('start', 'end')], dtype=float)
    if not np.isfinite(points).all():
        raise ValueError('Non-finite path coordinates')
    zmin, zmax = float(points[:, 2].min()), float(points[:, 2].max())
    height = float(tool.height) + zmax - zmin
    radius = float(tool.radius) + MERGE_ALLOWANCE
    lines = [m for m in local if m['kind'] in LINE]
    starts = np.asarray([m['start'][:2] for m in lines], dtype=float).reshape((-1, 2))
    ends = np.asarray([m['end'][:2] for m in lines], dtype=float).reshape((-1, 2))
    shapes = [_capsule(starts[i], ends[i], radius, zmin, height)
              for i in _representatives(starts, ends, MERGE_ALLOWANCE)]
    for m in local:
        if m['kind'] in LINE:
            continue
        if m.get('center') is None or m.get('normal') is None or not m.get('radius'):
            raise ValueError('Unsupported projected path')
        # Only arcs perpendicular to the tool axis have a directly defined
        # circular projection; do not silently approximate other curves.
        if abs(abs(float(m['normal'][2])) - 1) > 1e-7:
            raise ValueError('Nonplanar arc relative to tool axis')
        item = dict(m)
        item['start'] = [*m['start'][:2], zmin]
        item['end'] = [*m['end'][:2], zmin]
        item['center'] = [*m['center'][:2], zmin]
        shapes.append(build_arc(item, Tool(kind='flat', radius=radius, height=height)))
    if not shapes:
        raise ValueError('No supported projected motions')
    return _rigid(cq.Compound.makeCompound(shapes), basis)


def projected_common(envelope, workpiece):
    """Intersect individual covering solids, then union only nonempty results."""
    from engine import common
    hits = []
    for solid in envelope.Solids():
        result, volume = common(solid, workpiece)
        if volume > 1e-12:
            hits.extend(result.Solids())
    if not hits:
        return cq.Compound.makeCompound([]), 0.0
    merged = hits[0] if len(hits) == 1 else hits[0].fuse(*hits[1:])
    if not merged.isValid():
        raise ValueError('Projected intersection union is invalid')
    return merged, sum(abs(solid.Volume()) for solid in merged.Solids())
