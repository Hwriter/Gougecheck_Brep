import copy
import json
import sqlite3

import cadquery as cq
import pytest

import result_store


def test_restore_ignores_reference_order_but_checks_each_transform(tmp_path, monkeypatch):
    monkeypatch.setattr(result_store, 'STORE', tmp_path / 'results')
    source = tmp_path / 'part.prt'
    source.write_bytes(b'part')
    identity = [[1., 0., 0., 0.], [0., 1., 0., 0.],
                [0., 0., 1., 0.], [0., 0., 0., 1.]]
    frame = {
        'target_body_ids': ['b', 'a'],
        'target_instances': [{'body_id': 'b', 'matrix': identity},
                             {'body_id': 'a', 'matrix': identity}],
        'target_layer': 36,
        'display_bases': {'36': identity, '1': identity},
        'transforms': {'1': {'matrix': identity, 'body_ids': ['x', 'y'],
                             'surface_error_mm': 0.00001,
                             'candidates': [{'matrix': identity}]}},
    }
    shape = cq.Solid.makeBox(1, 1, 1)
    result_store.save_results(source, frame, [{'workpiece': shape, 'common': shape}])

    reordered = copy.deepcopy(frame)
    reordered['target_body_ids'].reverse()
    reordered['target_instances'].reverse()
    reordered['transforms']['1']['body_ids'].reverse()
    reordered['transforms']['1']['surface_error_mm'] = 0.00002
    reordered['transforms']['1']['candidates'] = []
    reordered['display_bases']['1'] = [[0., -1., 0., 0.], [1., 0., 0., 0.],
                                       [0., 0., 1., 0.], [0., 0., 0., 1.]]
    rows = result_store.load_results(source, reordered)
    assert len(rows) == 1
    assert rows[0]['common'].Volume() == pytest.approx(1.)

    changed = copy.deepcopy(reordered)
    changed['target_instances'][0]['matrix'][0][3] = .001
    with pytest.raises(ValueError):
        result_store.load_results(source, changed)

    changed = copy.deepcopy(reordered)
    changed['display_bases']['36'][0][3] = .001
    with pytest.raises(ValueError):
        result_store.load_results(source, changed)

    changed = copy.deepcopy(reordered)
    changed['transforms']['1']['matrix'][0][3] = .001
    with pytest.raises(ValueError):
        result_store.load_results(source, changed)


def test_sweep_is_not_saved_and_legacy_snapshot_remains_readable(tmp_path, monkeypatch):
    monkeypatch.setattr(result_store, 'STORE', tmp_path / 'results')
    source = tmp_path / 'part.prt'; source.write_bytes(b'part')
    frame = {'target_layer': 1, 'target_instances': [], 'transforms': {}, 'display_bases': {}}
    shape = cq.Solid.makeBox(1, 1, 1)
    tool = {'cutter_type': 1, 'diameter': 2., 'length': 5.}
    row = {'sweep': shape, 'common': shape, 'workpiece': shape, 'status': '干涉',
           'operation': {'identifier': 'op', 'tool_dimensions': tool}, 'path_motions': [{'start': [0, 0, 0]}]}
    snapshot = result_store.save_results(source, frame, [row])
    with sqlite3.connect(snapshot) as db:
        assert db.execute('SELECT sweep IS NULL FROM results').fetchone()[0]
    restored = result_store.load_results(source, frame)[0]
    assert restored['sweep'] is None and restored['sweep_available']
    assert restored['operation']['tool_dimensions'] == tool
    assert restored['common'].Volume() == pytest.approx(1.)
    unsafe = dict(row, operation={'identifier': 'op'})
    with pytest.raises(ValueError, match='缺少刀具或刀路参数'):
        result_store.save_results(source, frame, [unsafe])
    assert result_store.load_results(source, frame)[0]['operation']['tool_dimensions'] == tool

    # Emulate an older snapshot that stored the BRep and had no availability flag.
    with sqlite3.connect(snapshot) as db:
        data = json.loads(db.execute('SELECT data FROM results').fetchone()[0])
        del data['sweep_available']
        db.execute('UPDATE results SET data=?, sweep=?', (json.dumps(data), result_store._encode(shape)))
        info = json.loads(db.execute("SELECT value FROM metadata WHERE key='info'").fetchone()[0])
        info['version'] = 1
        db.execute("UPDATE metadata SET value=? WHERE key='info'", (json.dumps(info),))
    legacy = result_store.load_results(source, frame)[0]
    assert legacy['sweep_available'] and legacy['sweep'].Volume() == pytest.approx(1.)

