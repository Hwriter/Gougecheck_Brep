"""Run all saved operations on isolated PRT copies, preserving existing snapshots."""
import argparse
import json
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import result_store
from detection_history import append_detection_record
from run import Detector, base, export_prt_breps


class Progress:
    def emit(self, message):
        print(message, flush=True)


def measure_one(source, output_dir, journal):
    destination = output_dir / source.name
    if destination.exists():
        raise FileExistsError(str(destination))
    shutil.copy2(source, destination)
    print('\nSTART', source.name, flush=True)
    started = time.perf_counter()
    worker = base.Worker(str(destination), journal)
    result = []
    worker.done.connect(result.append)
    worker.run()
    if not result or result[0][0] != 'ok':
        raise RuntimeError('NX read failed: ' + (str(result[0][1]) if result else 'no result'))
    data = result[0][1]
    operations = data.get('operations', [])
    if not operations:
        raise RuntimeError('PRT contains no operations')
    progress = Progress()
    shapes = export_prt_breps(str(destination), journal, data.get('body_metadata', {}),
                              data.get('display_bodies', {}), data.get('fixed_frame'), progress)
    load_seconds = time.perf_counter() - started
    print('PRELOADED', source.name, 'operations', len(operations), 'bodies', len(shapes),
          'seconds', round(load_seconds, 3), flush=True)
    detector = Detector(operations, shapes, data.get('fixed_frame'), str(destination))
    metrics_path = output_dir / 'operation_metrics.jsonl'
    print('OPERATION_METRICS', metrics_path, flush=True)

    def record_operation(op, rows, seconds):
        record = {'identifier': op.get('identifier'), 'name': op.get('name'),
                  'motion_count': len(op.get('motions', [])), 'seconds': seconds,
                  'rows': len(rows),
                  'uncomputed': sum(str(r.get('status', '')).startswith('未计算') for r in rows),
                  'interference': sum(r.get('status') == '干涉' for r in rows),
                  'possible': sum(r.get('status') == '可能干涉' for r in rows)}
        with metrics_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        print('OP_DONE', json.dumps(record, ensure_ascii=True), flush=True)

    detector.operation_completed = record_operation
    payloads = []
    detector.done.connect(payloads.append)
    last_progress = [0.]

    def report_progress(message):
        now = time.monotonic()
        if now - last_progress[0] >= 15:
            last_progress[0] = now
            print('PROGRESS', source.name, message, flush=True)

    detector.progress.connect(report_progress)
    tick = time.perf_counter()
    detector.run()
    elapsed_ms = round((time.perf_counter() - tick) * 1000)
    if not payloads:
        raise RuntimeError('Detector did not return a result')
    payload = payloads[0]
    rows, cancelled, error = payload
    context = {'source': str(source), 'selected_count': len(operations),
               'total_count': len(operations),
               'motion_count': sum(len(op.get('motions', [])) for op in operations)}
    append_detection_record(context, payload, elapsed_ms, detector.save_message)
    record = {'source': str(source), 'copy': str(destination), 'operations': len(operations),
              'motion_count': context['motion_count'], 'preload_seconds': load_seconds,
              'detection_seconds': elapsed_ms / 1000., 'rows': len(rows),
              'uncomputed': sum(str(r.get('status', '')).startswith('未计算') for r in rows),
              'interference': sum(r.get('status') == '干涉' for r in rows),
              'possible': sum(r.get('status') == '可能干涉' for r in rows),
              'cancelled': bool(cancelled), 'error': error, 'save_message': detector.save_message}
    print('DONE', json.dumps(record, ensure_ascii=True), flush=True)
    if error or cancelled or detector.save_message != '结果已保存':
        raise RuntimeError('Detection did not finish and save successfully: ' + str(record))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('paths', nargs='+', type=Path)
    args = parser.parse_args()
    journal = shutil.which('run_journal.exe')
    if not journal:
        raise FileNotFoundError('run_journal.exe not found')
    root = Path(__file__).resolve().parent / 'benchmark_runs'
    root.mkdir(exist_ok=True)
    output_dir = root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output_dir.mkdir()
    result_store.STORE = output_dir / 'results'
    report = []
    for source in args.paths:
        try:
            report.append(measure_one(source.resolve(), output_dir, journal))
        except Exception:
            error = traceback.format_exc()
            report.append({'source': str(source), 'error': error})
            print('FAILED', source.name, error, flush=True)
        (output_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('REPORT', output_dir, flush=True)
    return 1 if any(item.get('error') for item in report) else 0


if __name__ == '__main__':
    sys.exit(main())
