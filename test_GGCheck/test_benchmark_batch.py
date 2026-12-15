import subprocess
import sys
import json

import run_benchmark_batch as batch


def test_status_records_completed_pending_and_timeout(tmp_path):
    target = tmp_path / 'status.md'
    records = [
        {'source': 'first.prt', 'state': '完成', 'elapsed': '8.1', 'operations': 4, 'rows': 12, 'uncomputed': 0},
        {'source': 'second.prt', 'state': '超时', 'elapsed': '180.0', 'message': '未完成'},
        {'source': 'third.prt', 'state': '等待'},
    ]
    batch.write_status(records, None, 'test time', 180, target)
    content = target.read_text(encoding='utf-8')
    assert '完成 1' in content and '失败或超时 1' in content and '等待 1' in content
    assert 'second.prt | 超时 | 180.0' in content
    assert '未完成' in content


def test_stop_only_own_spawned_process():
    process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        batch.stop_own_subprocess(process)
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_partial_counts_are_not_reported_as_complete(tmp_path):
    metrics = tmp_path / 'operation_metrics.jsonl'
    metrics.write_text(json.dumps({'rows': 4, 'uncomputed': 1}) + '\n' +
                       json.dumps({'rows': 7, 'uncomputed': 0}) + '\n', encoding='utf-8')
    log = tmp_path / 'worker.log'
    log.write_text('PRELOADED sample.prt operations 15 bodies 1 seconds 5\n'
                   'OPERATION_METRICS ' + str(metrics) + '\n', encoding='utf-8')
    record = {'source': 'sample.prt', 'state': '超时'}
    batch.update_partial_counts(record, log)
    assert record['state'] == '超时'
    assert record['operations'] == '2 / 15'
    assert record['rows'] == 11 and record['uncomputed'] == 1
