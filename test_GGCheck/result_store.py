"""One atomic SQLite snapshot per PRT, with native BRep data."""
import hashlib
import io
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import cadquery as cq

STORE = Path(__file__).resolve().parent / 'results'
VERSION = 2
SUPPORTED_VERSIONS = (1, VERSION)


def _json_default(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if hasattr(value, 'item'):
        return value.item()
    raise TypeError('无法保存数据类型：' + type(value).__name__)


def model_info(source):
    path = Path(source).resolve()
    stat = path.stat()
    identity = os.path.normcase(str(path))
    key = hashlib.sha256(identity.encode('utf-8')).hexdigest()
    return {'identity': identity, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}, STORE / (key + '.sqlite')


def _encode(shape):
    if shape is None:
        return None
    stream = io.BytesIO()
    if not shape.exportBrep(stream):
        raise RuntimeError('保存 BRep 失败')
    return stream.getvalue()


def _decode(blob):
    return cq.Shape.importBrep(io.BytesIO(blob)) if blob is not None else None


def _comparable_frame(frame):
    """Compare only the geometry inputs used to create the saved results.

    Diagnostic candidate lists, match scores and display-only viewpoints may
    change on re-export even when the selected geometry transform is identical.
    """
    frame = json.loads(json.dumps(frame, default=_json_default))
    if not isinstance(frame, dict):
        return frame
    identity = [[1., 0., 0., 0.], [0., 1., 0., 0.],
                [0., 0., 1., 0.], [0., 0., 0., 1.]]
    instances = frame.get('target_instances') or [
        {'body_id': body_id, 'matrix': identity}
        for body_id in frame.get('target_body_ids', [])
    ]
    instances = [{'body_id': str(item['body_id']), 'matrix': item.get('matrix', identity)}
                 for item in instances]
    instances.sort(key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=True))
    target_layer = str(frame.get('target_layer', 36))
    transforms = {str(layer): data.get('matrix')
                  for layer, data in frame.get('transforms', {}).items()}
    return {'target_layer': target_layer, 'target_instances': instances,
            'target_basis': frame.get('display_bases', {}).get(target_layer),
            'transforms': transforms}


def save_results(source, fixed_frame, rows, progress=None, cancelled=None):
    info, destination = model_info(source)
    STORE.mkdir(parents=True, exist_ok=True)
    handle, temp_path = tempfile.mkstemp(prefix='.result-', suffix='.tmp', dir=str(STORE))
    os.close(handle)
    try:
        with closing(sqlite3.connect(temp_path)) as db:
            db.execute('CREATE TABLE metadata (key TEXT PRIMARY KEY, value BLOB NOT NULL)')
            db.execute('CREATE TABLE results (id INTEGER PRIMARY KEY, data TEXT NOT NULL, sweep BLOB, common BLOB)')
            metadata = {'version': VERSION, 'source': info, 'fixed_frame': fixed_frame, 'count': len(rows)}
            db.execute('INSERT INTO metadata VALUES (?, ?)', ('info', json.dumps(metadata, ensure_ascii=False, default=_json_default)))
            work = next((r.get('workpiece') for r in rows if r.get('workpiece') is not None), None)
            if work is not None:
                db.execute('INSERT INTO metadata VALUES (?, ?)', ('workpiece', _encode(work)))
            for index, row in enumerate(rows):
                if cancelled and cancelled():
                    raise InterruptedError('已取消保存')
                op = row.get('operation') or {}
                data = {k: row.get(k) for k in ('name', 'kind', 'lines', 'volume', 'status', 'path_motions', 'depth', 'depth_error', 'depth_version', 'sweep_algorithm')}
                data['sweep_available'] = bool(row.get('sweep_available', row.get('sweep') is not None))
                if data['sweep_available'] and (not op.get('tool_dimensions') or not row.get('path_motions')):
                    raise ValueError('结果缺少刀具或刀路参数，无法在不保存扫掠体时可靠恢复')
                data['operation'] = {k: op[k] for k in ('identifier', 'name', 'msys', 'fixture_layer', 'frame_error', 'tool_dimensions', 'tool_name', 'tool_journal_id') if k in op} if op else None
                db.execute('INSERT INTO results VALUES (?, ?, ?, ?)',
                           (index, json.dumps(data, ensure_ascii=False, default=_json_default), None, _encode(row.get('common'))))
                if progress and (index+1) % 500 == 0:
                    progress(index+1, len(rows))
            db.commit()
        if cancelled and cancelled():
            raise InterruptedError('已取消保存')
        if model_info(source)[0] != info:
            raise RuntimeError('保存期间 PRT 已更改，未覆盖已有结果')
        os.replace(temp_path, destination)
        return destination
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def load_results(source, current_frame, progress=None):
    info, path = model_info(source)
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        entry = db.execute("SELECT value FROM metadata WHERE key='info'").fetchone()
        if not entry:
            raise ValueError('结果文件缺少元数据')
        stored = json.loads(entry[0])
        if stored.get('version') not in SUPPORTED_VERSIONS or stored.get('source') != info:
            raise ValueError('PRT 已更改或结果版本不兼容，不能自动恢复')
        if _comparable_frame(stored.get('fixed_frame')) != _comparable_frame(current_frame):
            raise ValueError('当前参考工件或实际计算用的夹位变换与保存结果不同，不能自动恢复')
        saved_work = db.execute("SELECT value FROM metadata WHERE key='workpiece'").fetchone()
        work = _decode(saved_work[0]) if saved_work else None
        rows = []
        for index, data, sweep, intersection in db.execute('SELECT id, data, sweep, common FROM results ORDER BY id'):
            row = json.loads(data)
            row['sweep_available'] = bool(row.get('sweep_available', sweep is not None))
            row.update(sweep=_decode(sweep), common=_decode(intersection), workpiece=work, _result_id=index)
            rows.append(row)
            if progress and (index+1) % 500 == 0:
                progress(index+1, stored['count'])
        if len(rows) != stored['count']:
            raise ValueError('结果文件记录不完整')
    return rows
