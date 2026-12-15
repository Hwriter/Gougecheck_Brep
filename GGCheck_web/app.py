"""Standalone web interface for the existing NX/BRep interference detector."""
import importlib.util
import hashlib
import re
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback
import uuid

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'test_GGCheck'))
spec = importlib.util.spec_from_file_location('ggcheck_web_detector', ROOT / 'test_GGCheck' / 'run.py')
gg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gg)
app = Flask(__name__, static_folder='static', static_url_path='/static')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024
jobs = {}
jobs_lock = threading.Lock()
execution_lock = threading.Lock()


def mesh(shape):
    if shape is None:
        return None
    vertices, triangles = shape.tessellate(0.08, 0.2)
    return {'vertices': [[float(p.x), float(p.y), float(p.z)] for p in vertices],
            'triangles': [list(t) for t in triangles]}


def public_row(i, row):
    depth = row.get('depth') or {}
    return {'id': i, 'operation_id': row.get('operation_id'), 'operation': row.get('name'), 'lines': row.get('lines'),
            'kind': row.get('kind'), 'status': row.get('status'),
            'volume': row.get('volume'), 'width': depth.get('value'),
            'width_error': row.get('depth_error')}


def update(job, **values):
    with jobs_lock:
        job.update(values)


class Progress:
    def __init__(self, job): self.job = job
    def emit(self, message):
        message = str(message)
        with jobs_lock:
            self.job['message'] = message
            if self.job.get('state') == 'detecting':
                match = re.search(r'\s+(\d+)\s*/\s*(\d+)\s*$', message)
                if match and int(match.group(2)) > 0:
                    self.job['current_motion'] = int(match.group(1))
                    self.job['total_motions'] = int(match.group(2))


class WebDetector(gg.Detector):
    """Detector.run executes in a Python thread, not a started QThread."""
    def __init__(self, job, operations, shapes, fixed_frame):
        super().__init__(operations, shapes, fixed_frame)
        self.web_job = job

    def isInterruptionRequested(self):
        return bool(self.web_job.get('cancel_requested')) or super().isInterruptionRequested()


def run_job(job):
    with execution_lock:
        try:
            if job.get('cancel_requested'):
                update(job, state='cancelled', message='检测已取消')
                return
            start = time.perf_counter()
            journal = shutil.which('run_journal.exe')
            if not journal:
                raise RuntimeError('找不到 run_journal.exe，请先将 NX 加入 PATH。')
            update(job, state='loading', message='正在从 PRT 读取工序与刀路')
            worker = gg.base.Worker(str(job['source']), journal)
            loaded = []
            worker.done.connect(loaded.append)
            worker.run()
            if not loaded or loaded[0][0] != 'ok':
                raise RuntimeError(str(loaded[0][1]) if loaded else 'PRT 读取没有返回结果')
            if job.get('cancel_requested'):
                update(job, state='cancelled', message='检测已取消')
                return
            data = loaded[0][1]
            operations = data.get('operations') or []
            if not operations:
                raise ValueError('PRT 中没有可检测的工序')
            fixed = data.get('fixed_frame')
            progress = Progress(job)
            shapes = gg.export_prt_breps(str(job['source']), journal, data.get('body_metadata', {}),
                                         data.get('display_bodies', {}), fixed, progress)
            if job.get('cancel_requested'):
                update(job, state='cancelled', message='检测已取消')
                return
            instances = gg.registered_reference_instances(fixed)
            work = [mesh(gg._rigid(shapes[x['body_id']], x['matrix'][:3, :3], x['matrix'][:3, 3]))
                    for x in instances]
            update(job, state='detecting', message='正在检测全部工序', work=work,
                   total_operations=len(operations), completed_operations=0)
            detector = WebDetector(job, operations, shapes, fixed)
            job['detector'] = detector
            if job.get('cancel_requested'):
                detector.requestInterruption()
            detector.progress.connect(progress.emit)
            def complete(op, rows, elapsed):
                for row in rows:
                    row['operation_id'] = op.get('identifier')
                with jobs_lock:
                    job['completed_operations'] += 1
                    job['current_motion'] = 0
                    job['total_motions'] = 0
                    job['message'] = '已完成 %d / %d 道工序：%s' % (job['completed_operations'], len(operations), op.get('name', ''))
            detector.operation_completed = complete
            payload = []
            detector.done.connect(payload.append)
            detection_start = time.perf_counter()
            detector.run()
            if job.get('cancel_requested') or (payload and payload[0][1]):
                update(job, state='cancelled', message='检测已取消')
                return
            if not payload or payload[0][2]:
                raise RuntimeError(str(payload[0][2]) if payload else '检测没有返回结果')
            rows = payload[0][0]
            update(job, state='done', message='检测完成', rows=rows, fixed=fixed, tree=data.get('tree'),
                   duration=time.perf_counter() - detection_start,
                   total_duration=time.perf_counter() - start)
        except Exception:
            update(job, state='error', message='检测失败', error=traceback.format_exc())


@app.get('/')
def index(): return send_from_directory(HERE / 'static', 'index.html')


@app.post('/api/jobs')
def create_job():
    f = request.files.get('file')
    if not f or not f.filename or not f.filename.lower().endswith('.prt'):
        return jsonify(error='请选择 PRT 文件'), 400
    identifier = uuid.uuid4().hex
    folder = HERE / 'uploads' / identifier
    folder.mkdir(parents=True)
    # ASCII filename avoids NX10 translator issues with arbitrary upload names.
    path = folder / 'source.prt'
    f.save(path)
    if not path.stat().st_size:
        return jsonify(error='文件为空'), 400
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    fingerprint = digest.hexdigest()
    job = {'id': identifier, 'source': path, 'filename': f.filename,
           'state': 'queued', 'message': '等待检测', 'work': None, 'fingerprint': fingerprint}
    with jobs_lock:
        existing = None if request.form.get('force') == '1' else next((item for item in jobs.values()
                         if item.get('fingerprint') == fingerprint and item.get('state') == 'done'), None)
        if existing is None:
            jobs[identifier] = job
    if existing is not None:
        path.unlink()
        folder.rmdir()
        return jsonify(id=existing['id'], reused=True, state=existing['state'])
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return jsonify(id=identifier, reused=False)


@app.get('/api/jobs/<identifier>')
def job_status(identifier):
    job = jobs.get(identifier)
    if not job: return jsonify(error='任务不存在'), 404
    keys = ('id', 'filename', 'state', 'message', 'error', 'total_operations', 'completed_operations', 'current_motion', 'total_motions', 'duration', 'total_duration')
    result = {k: job[k] for k in keys if k in job}
    if job['state'] == 'done':
        result['tree'] = job.get('tree')
        result['rows'] = [public_row(i, r) for i, r in enumerate(job['rows'])]
    return jsonify(result)


@app.post('/api/jobs/<identifier>/cancel')
def cancel_job(identifier):
    with jobs_lock:
        job = jobs.get(identifier)
        if not job:
            return jsonify(error='任务不存在'), 404
        if job.get('state') in ('done', 'error', 'cancelled'):
            return jsonify(state=job['state'])
        job['cancel_requested'] = True
        if job.get('state') == 'queued':
            job['state'] = 'cancelled'
            job['message'] = '检测已取消'
        else:
            job['message'] = '正在取消，等待当前 NX 导出或 BRep 运算结束'
        detector = job.get('detector')
        state = job['state']
    if detector is not None:
        detector.requestInterruption()
    return jsonify(state=state)


@app.get('/api/jobs/<identifier>/work')
def job_work(identifier):
    job = jobs.get(identifier)
    if not job or job.get('work') is None: return jsonify(error='工件尚未加载'), 404
    return jsonify(meshes=job['work'])


@app.post('/api/jobs/<identifier>/common-meshes')
def job_common_meshes(identifier):
    job = jobs.get(identifier)
    if not job or job.get('state') != 'done':
        return jsonify(error='结果尚未完成'), 404
    ids = (request.get_json(silent=True) or {}).get('ids')
    if not isinstance(ids, list) or len(ids) > 50 or any(type(i) is not int or i < 0 or i >= len(job['rows']) for i in ids):
        return jsonify(error='结果编号无效或超过批量上限'), 400
    try:
        return jsonify(meshes=[{'id': i, 'mesh': mesh(job['rows'][i].get('common'))} for i in ids])
    except Exception:
        return jsonify(error=traceback.format_exc()), 500


@app.get('/api/jobs/<identifier>/results/<int:index>/projection')
def job_projection(identifier, index):
    job = jobs.get(identifier)
    if not job or job.get('state') != 'done' or not 0 <= index < len(job['rows']):
        return jsonify(error='找不到检测结果'), 404
    row = job['rows'][index]
    if row.get('common') is None:
        return jsonify(error='该结果没有重合体'), 422
    try:
        _, data = gg.analyze_width(row, job['fixed'])
        return jsonify(value=float(data['value']),
                       projected=[np.asarray(e).tolist() for e in data['projected_edges']],
                       edges=[np.asarray(e).tolist() for e in data['edges']],
                       path=np.asarray(data['path']).tolist(),
                       measure=[np.asarray(data[k]).tolist() for k in ('point', 'boundary_point')])
    except Exception as exc:
        return jsonify(error=str(exc)), 422


@app.get('/api/jobs/<identifier>/results/<int:index>')
def job_result(identifier, index):
    job = jobs.get(identifier)
    if not job or job.get('state') != 'done' or not 0 <= index < len(job['rows']):
        return jsonify(error='结果不存在'), 404
    row = job['rows'][index]
    try:
        motion_lines = []
        op = row.get('operation') or {}
        rotation, origin = gg.visual.frame(op.get('msys'))
        target = str(job['fixed'].get('target_layer', 36))
        reg = gg.operation_display_matrix(job['fixed'], target, op)
        for motion in row.get('path_motions') or []:
            points = gg.visual.display_points(motion, rotation, origin)
            if points is not None:
                points = np.asarray(points) @ reg[:3, :3].T + reg[:3, 3]
                motion_lines.append(points.tolist())
        sweep = row.get('sweep')
        if sweep is None and gg.has_sweep(row):
            sweep = gg.rebuild_sweep(row, job['fixed'], op)
        return jsonify(row=public_row(index, row), sweep=mesh(sweep), common=mesh(row.get('common')), paths=motion_lines)
    except Exception:
        return jsonify(error=traceback.format_exc()), 500


if __name__ == '__main__':
    from werkzeug.serving import ThreadedWSGIServer
    import socket

    class SingleListener(ThreadedWSGIServer):
        # On Windows SO_REUSEADDR can silently route traffic to an older app.
        allow_reuse_address = sys.platform != 'win32'

        def server_bind(self):
            if sys.platform == 'win32':
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()

    with SingleListener('127.0.0.1', 5090, app) as server:
        print('GGCheck_web http://127.0.0.1:5090  ' + gg.WIDTH_METHOD, flush=True)
        server.serve_forever()
