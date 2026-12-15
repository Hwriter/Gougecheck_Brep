import pyvista as pv

import fixed_registration


def test_single_fixture_supports_opposite_tool_axes(monkeypatch):
    monkeypatch.setattr(fixed_registration, 'fixed_frame', lambda data: None)
    mesh = pv.Cube().triangulate()
    result = {'body_metadata': {'b': {'layer': 1, 'roles': ['cam_part']}},
              'operations': [
                  {'name': 'front', 'body_ids': ['b'], 'motions': [{}],
                   'msys': [0, 0, 0, 1, 0, 0, 0, 1, 0]},
                  {'name': 'back', 'body_ids': ['b'], 'motions': [{}],
                   'msys': [0, 0, 0, 1, 0, 0, 0, -1, 0]},
              ]}
    frame = fixed_registration.derive_fixed_frame(result, {'b': mesh})
    assert frame['target_layer'] == 1
    assert frame['target_body_ids'] == ['b']
    assert frame['transforms']['1']['source'] == 'single_fixture_native'
    assert [operation['setup'] for operation in result['operations']] == [1, 2]


def test_single_fixture_fallback_refuses_multiple_layers(monkeypatch):
    monkeypatch.setattr(fixed_registration, 'fixed_frame', lambda data: None)
    mesh = pv.Cube().triangulate()
    result = {'body_metadata': {'a': {'layer': 1}, 'b': {'layer': 36}},
              'operations': [{'name': 'a', 'body_ids': ['a']}, {'name': 'b', 'body_ids': ['b']}]}
    assert fixed_registration.derive_fixed_frame(result, {'a': mesh, 'b': mesh}) is None
