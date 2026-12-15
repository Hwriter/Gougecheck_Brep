import cadquery as cq
import pytest
from PySide6 import QtCore, QtTest, QtWidgets

import run
import detection_history


@pytest.mark.parametrize('cancel', [False, True])
def test_detection_timer_starts_after_validation_and_stops_on_done(tmp_path, monkeypatch, cancel):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    report = tmp_path / 'timings.md'
    monkeypatch.setattr(detection_history, 'REPORT_PATH', report)

    class FakeDetector(QtCore.QObject):
        progress = QtCore.Signal(str)
        done = QtCore.Signal(object)
        finished = QtCore.Signal()

        def __init__(self, operations, shapes, fixed_frame, source):
            super().__init__()
            self.source = source
            self.save_message = ''
            self.cancelled = False

        def start(self):
            QtCore.QTimer.singleShot(250, self.finish)

        def finish(self):
            self.done.emit(([], self.cancelled, None))
            self.finished.emit()

        def requestInterruption(self):
            self.cancelled = True

    monkeypatch.setattr(run, 'Detector', FakeDetector)
    window = run.Window()
    try:
        assert window.detect_elapsed.text().endswith('--')
        window.start_check()
        assert not window._detection_clock.isValid()
        source = tmp_path / 'part.prt'
        source.write_bytes(b'test')
        window.result = {'source': str(source), 'fixed_frame': {}}
        window.selected_ops = [{'identifier': 'op'}]
        window.brep_shapes = {'part': cq.Solid.makeBox(1, 1, 1)}
        window.brep_source = str(source)
        window.start_check()
        assert window._detection_tick.isActive()
        if cancel:
            window.stop_check()
        QtTest.QTest.qWait(350)
        app.processEvents()
        assert not window._detection_tick.isActive()
        assert window.detector is None
        text = window.detect_elapsed.text()
        assert not text.endswith('--')
        assert window._detection_clock.elapsed() >= 250
        recorded = report.read_text(encoding='utf-8')
        assert 'part.prt' in recorded
        assert ('已取消' if cancel else '完成') in recorded
        assert '| 1 | 0 | 0 |' in recorded
        QtTest.QTest.qWait(250)
        assert window.detect_elapsed.text() == text
    finally:
        window.close()
        app.processEvents()


def test_detection_elapsed_format_hours():
    assert run.Window._format_detection_elapsed(123456) == '02:03.4'
    assert run.Window._format_detection_elapsed(3600100) == '1:00:00.1'


def test_history_counts_results_and_preserves_multiple_runs(tmp_path):
    report = tmp_path / 'history.md'
    context = {'source': 'a|b.prt', 'selected_count': 2, 'total_count': 5, 'motion_count': 10}
    rows = [{'status': '干涉'}, {'status': '可能干涉'}, {'status': '未计算: unsupported'}]
    detection_history.append_detection_record(context, (rows, False, None), 1250, '结果已保存', report)
    detection_history.append_detection_record(context, ([], True, None), 75, '', report)
    lines = report.read_text(encoding='utf-8').splitlines()
    assert len(lines) == 2
    assert 'a\\|b.prt' in lines[0]
    assert '| 2 / 5 | 10 | 3 | 1 | 1 | 1 | 0.0208 | 完成 |' in lines[0]
    assert '| 0.0013 | 已取消 | 未保存' in lines[1]


def test_real_brep_detection_stops_clock_after_worker_finishes(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    report = tmp_path / 'timings.md'
    monkeypatch.setattr(detection_history, 'REPORT_PATH', report)
    monkeypatch.setattr(run, 'save_results', lambda *args, **kwargs: tmp_path / 'unused.sqlite')
    source = tmp_path / 'sample.prt'
    source.write_bytes(b'test')
    identity = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
    fixed = {'target_layer': 36, 'target_body_ids': ['part'],
             'target_instances': [{'body_id': 'part', 'matrix': identity}],
             'transforms': {'36': {'matrix': identity}}, 'display_bases': {'36': identity}}
    op = {'identifier': 'op', 'name': 'op', 'fixture_layer': 36,
          'msys': [0, 0, 0, 1, 0, 0, 0, 1, 0],
          'tool_dimensions': {'cutter_type': 1, 'diameter': 2., 'length': 3.},
          'motions': [{'kind': '\u6c34\u5e73\u76f4\u7ebf', 'rapid': False,
                       'start': [0, 0, 0], 'end': [2, 0, 0], 'axis': [0, 0, 1]}]}
    window = run.Window()
    try:
        window.result = {'source': str(source), 'fixed_frame': fixed}
        window.selected_ops = [op]
        window.brep_shapes = {'part': cq.Solid.makeBox(1, 1, 1, cq.Vector(30, 30, 30))}
        window.brep_source = str(source)
        window.start_check()
        for _ in range(100):
            QtTest.QTest.qWait(50)
            if window.detector is None:
                break
        assert window.detector is None
        assert not window._detection_tick.isActive()
        assert len(window.check_rows) == 1
        assert window.check_rows[0]['sweep'] is not None
        assert not window.detect_elapsed.text().endswith('--')
        saved = report.read_text(encoding='utf-8')
        assert 'sample.prt' in saved and '完成' in saved
        assert '| 1 | 1 | 0 | 0 | 0 |' in saved
    finally:
        window.close()
        app.processEvents()


def test_detector_operation_checkpoint_records_completed_brep_operation():
    identity = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
    fixed = {'target_layer': 36, 'target_body_ids': ['part'],
             'target_instances': [{'body_id': 'part', 'matrix': identity}],
             'transforms': {'36': {'matrix': identity}}, 'display_bases': {'36': identity}}
    op = {'identifier': 'op', 'name': 'op', 'fixture_layer': 36,
          'msys': [0, 0, 0, 1, 0, 0, 0, 1, 0],
          'tool_dimensions': {'cutter_type': 1, 'diameter': 2., 'length': 3.},
          'motions': [{'kind': '\u6c34\u5e73\u76f4\u7ebf', 'rapid': False,
                       'start': [0, 0, 0], 'end': [2, 0, 0], 'axis': [0, 0, 1]}]}
    detector = run.Detector([op], {'part': cq.Solid.makeBox(1, 1, 1, cq.Vector(30, 30, 30))}, fixed)
    completed, payloads = [], []
    detector.operation_completed = lambda operation, rows, elapsed: completed.append((operation, rows, elapsed))
    detector.done.connect(payloads.append)
    detector.run()
    assert len(completed) == 1 and completed[0][0]['identifier'] == 'op'
    assert len(completed[0][1]) == 1 and completed[0][1][0]['sweep'] is not None
    assert completed[0][2] >= 0 and payloads[0][2] is None
