"""Adapter to the simulation service's fixed-fixture view registration."""
from pathlib import Path
import sys
import numpy as np

SERVER = Path(r'D:\强瑞工作\4090Proj\Proj\tests\test_filling_path\Cut_By_Feature_Solid\tests\simulation_server')
if str(SERVER) not in sys.path:
    sys.path.insert(0, str(SERVER))
from sim_server.fixed_frame import fixed_frame, fixture_layer
from sim_server.nx_reader.registration import visible_part_bodies


def operation_display_matrix(fixed, basis, op):
    """Service order: selected display basis × fixture-to-target transform."""
    if op.get('frame_error'):
        raise ValueError(op['frame_error'])
    base = np.asarray(fixed['display_bases'][str(basis)], dtype=float)
    layer = str(op.get('fixture_layer'))
    match = fixed.get('transforms', {}).get(layer)
    if not match:
        raise ValueError(fixed.get('errors', {}).get(layer, '该工序装夹没有匹配矩阵'))
    return base @ np.asarray(match['matrix'], dtype=float)


def derive_fixed_frame(result, meshes):
    metadata = result.get('body_metadata', {})
    missing = [str(key) for key in metadata if str(key) not in meshes]
    if missing:
        raise ValueError('源实体未完整读取，不能安全推断固定工件：' + ', '.join(missing))
    sources = []
    for key, mesh in meshes.items():
        info = metadata[key]
        sources.append({'id': key, 'layer':info.get('layer'), 'is_blanked':info.get('is_blanked',False),
                        'roles':info.get('roles', []), 'bounds':info.get('bounds'),
                        'model':{'points':np.asarray(mesh.points), 'triangles':np.asarray(mesh.faces).reshape(-1,4)[:,1:]}})
    operations = []
    for op in result['operations']:
        layers = list(dict.fromkeys(metadata[str(k)].get('layer') for k in op.get('body_ids', []) if str(k) in metadata))
        layers = [x for x in layers if x is not None]
        op['geometry_layers'] = layers
        axis = None
        if op.get('msys') is not None:
            msys = np.asarray(op['msys'], dtype=float)
            if msys.shape == (9,):
                axis = np.cross(msys[3:6], msys[6:9])
        if axis is not None and np.linalg.norm(axis[:2]) < 1e-7 and abs(abs(axis[2])-1) < 1e-7:
            op['setup'] = 2 if axis[2] < 0 else 1
        elif op.get('motions'):
            op['frame_error'] = '工序坐标系刀轴不是 ±Z，仿真服务的固定装夹规则不适用'
        op['fixture_layer'] = fixture_layer(op)
        if not op.get('frame_error'):
            operations.append(op)
    excluded = list(result.get('excluded_scene_bodies', []))
    if result.get('scene_layout_revision', 0) >= 2 and result.get('visible_body_ids'):
        missing = [key for key in result['visible_body_ids'] if key not in meshes]
        if missing:
            raise ValueError('可见实体未完整读取，不能可靠识别毛坯或装夹：' + ', '.join(missing))
        _, detected = visible_part_bodies(result, meshes)
        excluded.extend(detected)
    data = {'source_bodies':sources, 'operations':operations, 'excluded_scene_bodies':excluded}
    derived = fixed_frame(data)
    if derived is not None:
        return derived

    # A part can use a single native workpiece for multiple machining axes.
    # Only fall back when every referenced part is present on the same layer;
    # the MSYS still transforms each operation's path independently.
    referenced = {str(key) for op in operations for key in op.get('body_ids', [])}
    if not referenced or any(key not in metadata or key not in meshes for key in referenced):
        return None
    layers = {metadata[key].get('layer') for key in referenced}
    if len(layers) != 1 or None in layers:
        return None
    excluded_ids = {str(item.get('body_id')) for item in excluded
                    if item.get('reason') in ('cam_blank', 'cam_check')}
    if any(key in excluded_ids or set(metadata[key].get('roles', [])) & {'cam_blank', 'cam_check'}
           for key in referenced):
        return None
    layer = next(iter(layers))
    if any(op.get('fixture_layer') != layer for op in operations):
        return None
    identity = np.eye(4).tolist()
    ids = sorted(referenced)
    return {'revision': 5, 'target_layer': layer, 'target_body_ids': ids,
            'target_instances': [{'body_id': key, 'matrix': identity} for key in ids],
            'transforms': {str(layer): {'matrix': identity, 'source': 'single_fixture_native'}},
            'errors': {}, 'display_bases': {str(layer): identity}, 'default_basis': layer}
