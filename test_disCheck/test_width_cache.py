import pytest

import width_cache


def test_width_cache_restores_separately_by_mode_and_skips_failures(tmp_path):
    snapshot = tmp_path / 'gg.sqlite'
    snapshot.write_bytes(b'snapshot')
    metadata = {'source': {'identity': 'part.prt'}, 'count': 2}
    cache = width_cache.WidthCache(snapshot, metadata, tmp_path / 'cache')
    assert cache.load() == {'mesh': {}, 'brep': {}}
    cache.save('mesh', {1: 0., 2: .25, 3: None})
    cache.save('brep', {1: .125})
    reopened = width_cache.WidthCache(snapshot, metadata, tmp_path / 'cache')
    assert reopened.load() == {'mesh': {1: 0., 2: .25}, 'brep': {1: .125}}
    changed_metadata = width_cache.WidthCache(snapshot, {'source': 'different'}, tmp_path / 'cache')
    assert changed_metadata.load() == {'mesh': {}, 'brep': {}}
    assert snapshot.read_bytes() == b'snapshot'
    reopened.path.rename(reopened.path.with_suffix('.moved'))


def test_changed_snapshot_and_algorithm_version_do_not_reuse_old_widths(tmp_path, monkeypatch):
    snapshot = tmp_path / 'gg.sqlite'
    snapshot.write_bytes(b'old')
    metadata = {'source': 'part.prt'}
    old = width_cache.WidthCache(snapshot, metadata, tmp_path / 'cache')
    old.save('brep', {1: .1})
    monkeypatch.setattr(width_cache, 'ALGORITHM_VERSION', width_cache.ALGORITHM_VERSION + 1)
    current = width_cache.WidthCache(snapshot, metadata, tmp_path / 'cache')
    assert current.load()['brep'] == {}
    current.save('brep', {1: .2})
    snapshot.write_bytes(b'new snapshot')
    with pytest.raises(ValueError):
        current.save('brep', {1: .3})
    changed = width_cache.WidthCache(snapshot, metadata, tmp_path / 'cache')
    assert changed.load()['brep'] == {}
    changed.save('mesh', {1: .4})
    assert changed.load() == {'mesh': {1: .4}, 'brep': {}}


def test_witness_details_remain_compatible_with_scalar_only_cache(tmp_path):
    snapshot = tmp_path / 'gg.sqlite'
    snapshot.write_bytes(b'snapshot')
    cache = width_cache.WidthCache(snapshot, {'count': 2}, tmp_path / 'cache')
    cache.save('brep', {1: .1})
    assert cache.load_details('brep') == {}
    detail = {'value': .1, 'point': [1., 2., 3.], 'boundary_point': [1., 2., 2.]}
    cache.save_details('brep', {1: detail})
    assert cache.load_details('brep') == {1: detail}
    cache.save('brep', {1: .2})
    assert cache.load_details('brep') == {}
