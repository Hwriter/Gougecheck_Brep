"""Classify source NX CLSF records without replacing arcs by polylines."""
from collections import Counter
from pathlib import Path
import json
import math
import numpy as np


def read_text(path):
    data = Path(path).read_bytes()
    try:
        return data.decode('utf-8-sig')
    except UnicodeDecodeError:
        return data.decode('gb18030')


def classify_clsf(text, tol=1e-5):
    """Preserve command boundaries and report unsupported records explicitly.

    Coordinates and directions refer to the CLSF MCS, not the PRT world frame.
    CYCLE is intentionally not inferred as a normal GOTO move.
    """
    previous = None
    circle = None
    rapid = False
    cycle = None
    axis = np.array([0., 0., 1.])
    msys = None
    rows, warnings = [], []
    pending = ''
    ignored = {'TOOL PATH','PAINT','END-OF-PATH','FINI','PPRINT','TLDATA','MSYS','CUTCOM','LOAD','FEDRAT','SPINDL','COOLNT','UNITS'}
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('$$'):
            continue
        pending += line.rstrip('$')
        if line.endswith('$'):
            continue
        line, pending = pending, ''
        cmd, _, rest = line.partition('/')
        tokens = [x.strip() for x in rest.split(',')]
        try:
            if cmd == 'MSYS':
                values = np.asarray([float(x) for x in tokens], float)
                if len(values) != 9 or not np.isfinite(values).all() or msys is not None:
                    raise ValueError('MSYS 无效或重复')
                msys = values.tolist()
            elif cmd == 'RAPID':
                rapid = True
            elif cmd == 'CYCLE':
                if tokens[0] == 'OFF':
                    cycle = None
                elif tokens[0] in ('DRILL', 'ON'):
                    if tokens[0] == 'ON' and not isinstance(cycle, dict):
                        raise ValueError('CYCLE/ON 缺少循环定义')
                    values = dict(cycle) if tokens[0] == 'ON' else {}
                    for i, token in enumerate(tokens[:-1]):
                        if token in ('RAPTO','FEDTO','RTRCTO','STEP'):
                            values[token] = tokens[i+1]
                    if any(x in tokens for x in ('BREAK','BORE','TAP')) or not {'RAPTO','FEDTO'} <= values.keys():
                        warnings.append(f'第 {line_number} 行：该循环未展开 {line}')
                        cycle = 'unsupported'
                    else:
                        cycle = values
                else:
                    warnings.append(f'第 {line_number} 行：未识别的循环 {line}')
                    cycle = 'unsupported'
            elif cmd == 'CIRCLE':
                if circle is not None:
                    raise ValueError('前一个 CIRCLE 尚未关联 GOTO')
                repeats = 1
                if 'TIMES' in tokens:
                    i = tokens.index('TIMES')
                    if i != len(tokens)-2:
                        raise ValueError('CIRCLE TIMES 格式不支持')
                    repeat_value = float(tokens[-1])
                    if not math.isfinite(repeat_value) or repeat_value != int(repeat_value) or not 1 <= repeat_value <= 1000:
                        raise ValueError('CIRCLE TIMES 必须为 1..1000 的整数')
                    repeats = int(repeat_value)
                    tokens = tokens[:i]
                values = np.asarray([float(x) for x in tokens], float)
                if len(values) < 7 or not np.isfinite(values).all() or np.linalg.norm(values[3:6]) < 1e-8 or values[6] <= 0:
                    raise ValueError('CIRCLE 几何无效')
                circle = (values, repeats, line)
            elif cmd == 'GOTO':
                v = np.asarray([float(x) for x in tokens], float)
                if len(v) not in (3, 6) or not np.isfinite(v).all():
                    raise ValueError('GOTO 参数无效')
                end = v[:3]
                if len(v) == 6:
                    norm = np.linalg.norm(v[3:])
                    if norm < 1e-8:
                        raise ValueError('刀轴为零')
                    axis = v[3:] / norm
                if cycle and not rapid:
                    if not isinstance(cycle, dict):
                        rows.append({'kind':'循环未展开', 'rapid':False, 'start':None, 'end':end.tolist(), 'line':line_number, 'source':line})
                        previous = None
                    else:
                        approach = end + axis * float(cycle['RAPTO'])
                        bottom = end + axis * float(cycle['FEDTO'])
                        retract = cycle.get('RTRCTO', 'AUTO')
                        safe = end + axis * float(cycle['RAPTO'] if retract == 'AUTO' else retract)
                        def add_cycle_line(a, b, is_rapid):
                            d = b-a; xy = np.linalg.norm(d[:2]); z = abs(d[2])
                            if np.linalg.norm(d) <= tol: return
                            kind = '垂直直线' if xy<=tol else '水平直线' if z<=tol else '斜向直线'
                            rows.append({'kind':kind, 'rapid':is_rapid, 'start':a.tolist(), 'end':b.tolist(),
                                         'line':line_number, 'source':line, 'axis':axis.tolist(), 'expanded_cycle':True})
                        if previous is not None:
                            lift = previous + axis * max(0, np.dot(safe-previous, axis))
                            add_cycle_line(previous, lift, True); add_cycle_line(lift, safe, True); add_cycle_line(safe, approach, True)
                        add_cycle_line(approach, bottom, False); add_cycle_line(bottom, safe, True)
                        previous = safe
                elif previous is not None:
                    delta = end - previous
                    row = {'rapid':rapid, 'start':previous.tolist(), 'end':end.tolist(), 'line':line_number, 'source':line, 'axis':axis.tolist()}
                    if circle:
                        values, repeats, circle_source = circle
                        center, normal, radius = values[:3], -values[3:6], values[6]
                        normal = normal / np.linalg.norm(normal)
                        a, b = previous-center, end-center
                        dz = float(np.dot(delta, normal))
                        u, v = a - np.dot(a,normal)*normal, b - np.dot(b,normal)*normal
                        ra, rb = np.linalg.norm(u), np.linalg.norm(v)
                        if ra < 1e-8 or abs(ra-radius)>.002 or abs(rb-radius)>.002:
                            raise ValueError('CIRCLE 起终点与半径不一致')
                        angle = math.atan2(np.dot(v,np.cross(normal,u/ra)), np.dot(v,u/ra)) % (2*math.pi)
                        if angle < 1e-8: angle = 2*math.pi
                        angle += (repeats-1)*2*math.pi
                        axial = abs(dz)>tol
                        parallel_z = bool(abs(abs(normal[2])-1) < 1e-7)
                        row.update(kind=('螺旋下降' if delta[2] < -tol else '螺旋上升' if delta[2] > tol else '斜轴螺旋') if axial else ('整圆' if angle >= 2*math.pi-1e-8 else '圆弧'),
                                   center=center.tolist(), normal=normal.tolist(), radius=float(radius), angle_degrees=math.degrees(angle),
                                   axial_change=dz, z_axis_parallel=parallel_z, circle_parameters=values.tolist(), circle_source=circle_source, repeats=repeats)
                        if axial and not parallel_z:
                            row['kind'] = '斜轴螺旋'
                    else:
                        xy = np.linalg.norm(delta[:2]); z = abs(delta[2])
                        row['kind'] = '零位移' if np.linalg.norm(delta)<=tol else '垂直直线' if xy<=tol else '水平直线' if z<=tol else '斜向直线'
                    rows.append(row)
                    previous = end
                else:
                    if circle:
                        raise ValueError('CIRCLE 前缺少可靠起点')
                    previous = end
                rapid = False
                circle = None
            elif cmd == 'UNITS' and tokens[0] not in ('MM', 'MILLIMETERS'):
                raise ValueError('仅支持毫米 CLSF，不允许猜测单位')
            elif cmd not in ignored:
                warnings.append(f'第 {line_number} 行：未识别记录 {line}')
        except (ValueError, IndexError) as exc:
            if cmd == 'UNITS':
                raise ValueError(str(exc)) from exc
            if cmd == 'MSYS':
                # Do not draw a mixed-frame operation in a guessed frame.
                msys = None
            warnings.append(f'第 {line_number} 行：{exc}；{line}')
            rows.append({'kind':'未能分类', 'rapid':rapid, 'start':previous.tolist() if previous is not None else None,
                         'end':None, 'line':line_number, 'source':line, 'error':str(exc)})
            previous, circle, rapid = None, None, False
    if pending or circle is not None:
        warnings.append('文件尾存在未完成的续行或圆弧记录')
    return {'motions':rows, 'counts':dict(Counter(x['kind'] for x in rows)), 'warnings':warnings,
            'coordinates':'CLSF MCS / mm', 'msys':msys}


def classify_export(folder):
    folder = Path(folder).resolve()
    manifest = json.loads(read_text(folder/'manifest.json'))
    operations = []
    for op in manifest.get('operations', []):
        entry = {'identifier':op.get('identifier'), 'name':op.get('name'), 'groups':op.get('groups', []), 'error':op.get('error'), 'body_ids':op.get('body_ids',[])}
        if not entry['error'] and op.get('file'):
            filename = (folder/op['file']).resolve()
            if not filename.is_relative_to(folder):
                raise ValueError('工序文件路径越界')
            try:
                entry.update(classify_clsf(read_text(filename)))
            except Exception as exc:
                entry['error'] = str(exc)
        elif not entry['error']:
            entry['error'] = '没有 CLSF 文件'
        operations.append(entry)
    return {'source':manifest.get('source'), 'units':'mm', 'operations':operations, 'tree':manifest.get('tree'),
            'body_metadata':manifest.get('bodies', {}), 'geometry_groups':manifest.get('geometry_groups', []),
            'visible_body_ids':manifest.get('visible_body_ids', []), 'scene_layout_revision':manifest.get('scene_layout_revision', 0)}
