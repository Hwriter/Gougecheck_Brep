import importlib.util
from pathlib import Path
import time
from types import SimpleNamespace

import cadquery as cq
import pytest
from PySide6 import QtCore

import result_store
from test_disCheck.width_cache import WidthCache


spec = importlib.util.spec_from_file_location('gg_width_test_window', Path(__file__).with_name('run.py'))
gg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gg)


def example():
    identity = [[1., 0., 0., 0.], [0., 1., 0., 0.],
                [0., 0., 1., 0.], [0., 0., 0., 1.]]
    fixed = {'target_layer': 36, 'target_body_ids': ['b'],
             'target_instances': [{'body_id': 'b', 'matrix': identity}],
             'display_bases': {'36': identity}, 'transforms': {'36': {'matrix': identity}}}
    work = cq.Solid.makeBox(10, 10, 5)
    common = cq.Solid.makeBox(.1, 2, 2, cq.Vector(9.9, 4, 1))
    row = {'name': 'op', 'kind': 'line', 'lines': '[1]', 'volume': common.Volume(),
           'status': '干涉', 'workpiece': work, 'sweep': common, 'common': common,
           'operation': {'identifier': 'op', 'fixture_layer': 36,
                         'msys': [0, 0, 0, 1, 0, 0, 0, 1, 0],
                         'tool_dimensions': {'cutter_type': 1, 'diameter': 2., 'length': 5.}},
           'path_motions': [{'start': [9.9, 4, 1], 'end': [9.9, 6, 1],
                             'axis': [0, 0, 1], 'kind': 'line'}]}
    return fixed, row


def test_width_uses_brep_projection_and_rejects_changing_axis():
    fixed, row = example()
    depth, projection = gg.analyze_width(row, fixed)
    assert depth['value'] == pytest.approx(.1, abs=1e-6)
    assert depth['method'] == gg.WIDTH_METHOD
    assert projection['projected_edges']
    row['path_motions'].append(dict(row['path_motions'][0], axis=[1, 0, 0]))
    with pytest.raises(ValueError, match='刀轴'):
        gg.analyze_width(row, fixed)


def test_new_detection_computes_brep_width(monkeypatch):
    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    fixed, row = example()
    motion = dict(row['path_motions'][0], kind='水平直线', rapid=False, source_lines=[1])
    operation = dict(row['operation'], name='op', motions=[motion])
    monkeypatch.setattr(gg, 'cutter_tool', lambda op: object())
    monkeypatch.setattr(gg, 'merge_lines', lambda motions: motions)
    monkeypatch.setattr(gg, 'transformed', lambda shape, msys: shape)
    monkeypatch.setattr(gg, 'common', lambda sweep, work: (row['common'], row['common'].Volume()))
    class Sweep:
        def sweep(self, _motion, _tool):
            return row['common']
    monkeypatch.setattr(gg, 'SweepCache', Sweep)
    detector = gg.Detector([operation], {'b': row['workpiece']}, fixed); output = []
    detector.done.connect(output.append); detector.run()
    results, _, error = output[0]
    assert error is None and results[0]['depth']['value'] == pytest.approx(.1, abs=1e-6)
    assert results[0]['depth_version'] == gg.WIDTH_METHOD
    assert app is not None


def test_restore_scalar_cache_and_persist_computed_witness(tmp_path, monkeypatch):
    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    monkeypatch.setattr(result_store, 'STORE', tmp_path / 'snapshots')
    monkeypatch.setattr(gg, 'WidthCache', lambda path, metadata: WidthCache(path, metadata, tmp_path / 'widths'))
    source = tmp_path / 'part.prt'; source.write_bytes(b'part')
    fixed, row = example()
    old = dict(row, depth={'value': 123.}, depth_version=None)
    unsupported = {'name': 'drill', 'kind': '', 'lines': '', 'status': '未计算',
                   'sweep': None, 'common': None, 'workpiece': row['workpiece'],
                   'operation': None, 'path_motions': None}
    malformed = dict(old, sweep=None, path_motions=None)
    gg.save_results(source, fixed, [unsupported, malformed, old, old])
    cache = gg.open_width_cache(source)
    cache.save('brep', {1: .2, 2: .1})
    loader = gg.ResultLoader(str(source), fixed); received = []
    loader.loaded.connect(received.append); loader.run()
    rows, error = received[0]
    assert error is None and rows[1]['depth'] is None and rows[2]['depth']['value'] == .1
    assert rows[3]['depth'] is None  # Old estimator is not mixed into BRep results.
    entry = {key: rows[3].get(key) for key in ('_result_id', 'operation', 'path_motions')}
    worker = gg.WidthWorker([entry], fixed, loader.width_cache); batches = []
    worker.batch.connect(batches.append); worker.run()
    assert batches[0][3]['depth']['value'] == pytest.approx(.1, abs=1e-6)
    assert loader.width_cache.load_details('brep')[3]['point']
    again = gg.ResultLoader(str(source), fixed); loaded = []
    again.loaded.connect(loaded.append); again.run()
    assert loaded[0][0][3]['depth']['boundary_point']
    assert app is not None


def test_width_worker_cancellation_saves_partial_results(tmp_path, monkeypatch):
    app = QtCore.QCoreApplication.instance() or QtCore.QCoreApplication([])
    monkeypatch.setattr(result_store, 'STORE', tmp_path / 'snapshots')
    monkeypatch.setattr(gg, 'WidthCache', lambda path, metadata: WidthCache(path, metadata, tmp_path / 'widths'))
    source = tmp_path / 'part.prt'; source.write_bytes(b'part')
    fixed, row = example()
    gg.save_results(source, fixed, [row] * 60)
    cache = gg.open_width_cache(source)
    def fast_width(_row, _fixed):
        time.sleep(.01)
        return {'value': .1, 'point': [0, 0, 0], 'boundary_point': [1, 0, 0]}, {}
    monkeypatch.setattr(gg, 'analyze_width', fast_width)
    entries = [dict(_result_id=i, operation=row['operation'], path_motions=row['path_motions']) for i in range(60)]
    worker = gg.WidthWorker(entries, fixed, cache)
    loop = QtCore.QEventLoop(); batches = []
    worker.batch.connect(batches.append)
    worker.progress.connect(lambda message: worker.requestInterruption() if '3 / 60' in message else None)
    worker.finished.connect(loop.quit)
    QtCore.QTimer.singleShot(10000, loop.quit)
    worker.start(); loop.exec(); worker.wait(10000)
    assert not worker.isRunning()
    saved = cache.load()['brep']
    assert 1 <= len(saved) < 60
    assert sum(len(batch) for batch in batches) == len(saved)
    assert len(cache.load_details('brep')) == len(saved)
    assert app is not None


def test_mesh_bounds_fallback_requires_unique_step_solid():
    import numpy as np
    import pyvista as pv
    mesh = pv.Cube(bounds=(0, 1, 0, 1, 0, 1)).triangulate()
    solid = cq.Solid.makeBox(1, 1, 1)
    bounds = np.array([0., 0., 0., 1., 1., 1.])
    conservative = np.array([-.2, 0., 0., 1.2, 1., 1.])
    assert gg.match_imported_body('b', conservative, [(solid, bounds)], {'b': mesh}) is solid
    with pytest.raises(RuntimeError, match='无法可靠区分'):
        gg.match_imported_body('b', conservative, [(solid, bounds), (solid, bounds)], {'b': mesh})
    with pytest.raises(RuntimeError, match='无法可靠区分'):
        gg.match_imported_body('b', bounds, [(solid, bounds), (solid, bounds)], {'b': mesh})


@pytest.mark.parametrize('kind', ['line', 'arc', 'hole'])
def test_saved_result_rebuilds_sweep_without_persisting_it(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(result_store, 'STORE', tmp_path / 'snapshots')
    source = tmp_path / 'part.prt'; source.write_bytes(b'part')
    fixed, row = example()
    operation = dict(row['operation'], msys=[1, 2, 3, 1, 0, 0, 0, -1, 0],
                     tool_dimensions={'cutter_type': 1, 'diameter': 2., 'length': 5.})
    line = {'kind': '水平直线', 'start': [1., 0., 0.], 'end': [3., 0., 0.], 'axis': [0., 0., 1.]}
    arc = {'kind': '圆弧', 'start': [2., 0., 0.], 'end': [0., 2., 0.],
           'center': [0., 0., 0.], 'normal': [0., 0., 1.], 'radius': 2.,
           'angle_degrees': 90., 'axis': [0., 0., 1.]}
    motions = [arc if kind == 'arc' else line]
    tool = gg.cutter_tool(operation)
    shape = gg.hole_envelope(motions, tool) if kind == 'hole' else gg.SweepCache().sweep(motions[0], tool)
    original = gg.transformed(shape, operation['msys'])
    row.update(operation=operation, path_motions=motions, sweep=original,
               kind='铣孔整体投影' if kind == 'hole' else motions[0]['kind'])
    if kind == 'hole':
        row['sweep_algorithm'] = 'projected_path_v1'
    gg.save_results(source, fixed, [row])
    restored = gg.load_results(source, fixed)[0]
    assert restored['sweep'] is None and gg.has_sweep(restored)
    rebuilt = gg.rebuild_sweep(restored, fixed, restored['operation'])
    assert rebuilt.Volume() == pytest.approx(original.Volume(), rel=1e-8)
    assert original.cut(rebuilt).Volume() == pytest.approx(0., abs=1e-7)
    assert rebuilt.cut(original).Volume() == pytest.approx(0., abs=1e-7)


def test_legacy_sweep_rebuild_recovers_tool_from_matching_operation():
    _, row = example()
    original = dict(row['operation'], tool_dimensions={'cutter_type': 1, 'diameter': 2., 'length': 5.})
    row['operation'] = {key: value for key, value in row['operation'].items() if key != 'tool_dimensions'}
    window = SimpleNamespace(result={'operations': [original]})
    assert gg.Window._sweep_operation(window, row)['tool_dimensions'] == original['tool_dimensions']
    original['msys'] = [0, 0, 1, 1, 0, 0, 0, 1, 0]
    with pytest.raises(ValueError, match='坐标'):
        gg.Window._sweep_operation(window, row)

