"""Independently benchmark distinct PRTs without blocking the whole queue."""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parent
STATE_PATH = ROOT / '批量全工序测试状态.md'


def find_sources():
    candidates = []
    # Put known production-like samples first, followed by historical examples.
    for db_path in (ROOT / 'results').glob('*.sqlite'):
        try:
            with sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True) as db:
                info = json.loads(db.execute("SELECT value FROM metadata WHERE key='info'").fetchone()[0])
            candidates.append(Path(info['source']['identity']))
        except (OSError, ValueError, sqlite3.Error, TypeError):
            continue
    candidates += list((ROOT / 'validation_samples').glob('*.prt'))
    library = list(Path('D:/').glob('*/4090Proj/Proj/tests/test_filling_path/Cut_By_Feature_Solid/tests/simulation_onWeb/data/library'))
    if library:
        candidates += sorted(library[0].rglob('*.prt'), key=lambda p: p.stat().st_size)
    seen, result = set(), []
    for path in candidates:
        try:
            if not path.is_file():
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest not in seen:
                seen.add(digest)
                result.append((path.resolve(), digest))
        except OSError:
            continue
    # One complete full-operation run is already recorded in the statistics.
    already_done = ROOT / 'validation_samples' / '02430ygf-0mg-001_jig.prt'
    if already_done.is_file():
        digest = hashlib.sha256(already_done.read_bytes()).hexdigest()
        result = [(path, key) for path, key in result if key != digest]
    # Start with the known smaller multi-operation sample. The previously
    # blocked model is deferred so the rest of the dataset can make progress.
    def priority(item):
        name = str(item[0]).lower()
        if 'nydjxy-bzj-029' in name:
            return 0
        if '9206-bzj-024' in name:
            return 1
        if '111_ep286940-4-a_' in name:
            return 3
        return 2
    result.sort(key=priority)
    return result


def esc(value):
    return str(value).replace('|', '\\|').replace('\n', ' ').replace('\r', ' ')


def write_status(records, active, started, timeout, target):
    completed = sum(r['state'] == '完成' for r in records)
    failed = sum(r['state'] in ('失败', '超时') for r in records)
    pending = sum(r['state'] == '等待' for r in records)
    lines = ['# 批量全工序测试状态', '',
             '启动时间：%s；共 %d 个去重 PRT，完成 %d，失败或超时 %d，等待 %d。' %
             (started, len(records), completed, failed, pending), '',
             '每个 PRT 在独立进程中按全部工序运行，单工件总时限 %d 秒（包含读取和预加载）；'
             '超时或失败会继续下一个，不能视为完整检测结果。' % timeout,
             '检测耗时仅在完整完成时写入[检测耗时统计](检测耗时统计.md)。'
             '进程为低优先级，其他程序负载会影响耗时。', '']
    if active:
        lines += ['当前：%s；已运行 %s 秒。' % (esc(active['source']), active['elapsed']),
                  '最近进度：' + esc(active.get('progress') or '正在读取或计算'), '']
    lines += ['| PRT | 状态 | 总运行时间 / 秒 | 已完成 / 总工序 | 结果行（已完成工序） | 未计算 | 最近进度或原因 |',
              '| --- | --- | ---: | ---: | ---: | ---: | --- |']
    for r in records:
        lines.append('| %s | %s | %s | %s | %s | %s | %s |' % tuple(esc(r.get(k, ''))
            for k in ('source', 'state', 'elapsed', 'operations', 'rows', 'uncomputed', 'message')))
    temp = target.with_name(target.name + '.tmp')
    temp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    os.replace(temp, target)


def last_progress(log_path):
    try:
        lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
        for line in reversed(lines):
            if line.startswith(('PROGRESS ', 'PRELOADED ', 'OP_DONE ', 'FAILED ', 'DONE ')):
                return line[:600]
        return lines[-1][:600] if lines else ''
    except OSError:
        return ''


def update_partial_counts(record, log_path):
    """Retain completed-operation statistics even if a model times out."""
    try:
        lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
        preload = next((line for line in lines if line.startswith('PRELOADED ')), '')
        match = re.search(r' operations (\d+) bodies ', preload)
        metrics = next((line[len('OPERATION_METRICS '):] for line in lines
                        if line.startswith('OPERATION_METRICS ')), '')
        if not metrics or not Path(metrics).is_file():
            if match:
                record['operations'] = '0 / ' + match.group(1)
            return
        entries = [json.loads(line) for line in Path(metrics).read_text(encoding='utf-8').splitlines() if line]
        record['operations'] = '%d / %s' % (len(entries), match.group(1) if match else '?')
        record['rows'] = sum(item['rows'] for item in entries)
        record['uncomputed'] = sum(item['uncomputed'] for item in entries)
    except (OSError, ValueError, KeyError):
        return


def stop_own_subprocess(process):
    """Stop only this batch's child and any NX processes it started."""
    try:
        descendants = psutil.Process(process.pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        descendants = []
    for child in reversed(descendants):
        try:
            child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', type=Path, help='Existing batch directory to resume')
    parser.add_argument('--retry-timeouts', action='store_true', help='Retry incomplete timed-out models')
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error('timeout must be positive')
    sources = find_sources() if args.resume is None else []
    if args.limit and args.resume is None:
        sources = sources[:args.limit]
    if args.dry_run:
        print('DISTINCT_PRTS', len(sources), flush=True)
        for path, _ in sources:
            print(str(path), flush=True)
        return
    started = datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')
    if args.resume is not None:
        batch_dir = args.resume.resolve()
        if not batch_dir.is_relative_to((ROOT / 'benchmark_runs').resolve()):
            parser.error('resume directory must be inside benchmark_runs')
        records = json.loads((batch_dir / 'records.json').read_text(encoding='utf-8'))
        for record in records:
            if record.get('state') == '运行中':
                record['state'] = '等待'
            elif args.retry_timeouts and record.get('state') == '超时':
                record.setdefault('previous_attempts', []).append({
                    key: record.get(key) for key in ('state', 'elapsed', 'operations', 'rows', 'uncomputed', 'message', 'log')
                })
                record['state'] = '等待'
    else:
        batch_dir = ROOT / 'benchmark_runs' / ('batch_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        batch_dir.mkdir(parents=True)
        records = [{'source': str(path), 'sha256': digest, 'state': '等待'} for path, digest in sources]
    print('DISTINCT_PRTS', len(records), flush=True)
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
    for i, record in enumerate(records):
        if record['state'] != '等待':
            continue
        log_path = batch_dir / ('%03d.log' % (i + 1))
        if log_path.exists():
            log_path = batch_dir / ('%03d_retry_%s.log' % (i + 1, datetime.now().strftime('%H%M%S_%f')))
        record['state'] = '运行中'
        tick = time.monotonic()
        with log_path.open('wb') as log:
            process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'benchmark_all_operations.py'), record['source']],
                                       stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=flags)
            print('START', i + 1, '/', len(records), record['source'], flush=True)
            while process.poll() is None:
                elapsed = time.monotonic() - tick
                record['elapsed'] = '%.1f' % elapsed
                record['message'] = last_progress(log_path)
                update_partial_counts(record, log_path)
                write_status(records, {'source': record['source'], 'elapsed': record['elapsed'],
                                       'progress': record['message']}, started, args.timeout, STATE_PATH)
                if elapsed >= args.timeout:
                    # Only terminate the child launched by this batch. Its PRT
                    # and snapshot live in its own isolated output directory.
                    stop_own_subprocess(process)
                    record['state'] = '超时'
                    record['message'] = '超过单工件时限；未完成，不计为完整检测'
                    break
                time.sleep(2)
        record['elapsed'] = '%.1f' % (time.monotonic() - tick)
        update_partial_counts(record, log_path)
        if record['state'] != '超时':
            log_text = log_path.read_text(encoding='utf-8', errors='replace')
            done = [line[5:] for line in log_text.splitlines() if line.startswith('DONE ')]
            if process.returncode == 0 and done:
                payload = json.loads(done[-1])
                record.update(state='完成', operations='%s / %s' % (payload['operations'], payload['operations']), rows=payload['rows'],
                              uncomputed=payload['uncomputed'],
                              message='检测 %.3f 秒；读取和预加载 %.3f 秒' %
                              (payload['detection_seconds'], payload['preload_seconds']))
            else:
                record['state'] = '失败'
                record['message'] = last_progress(log_path) or ('exit=%s' % process.returncode)
        record['log'] = str(log_path)
        (batch_dir / 'records.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
        write_status(records, None, started, args.timeout, STATE_PATH)
        print('END', i + 1, record['state'], record['elapsed'], flush=True)
    print('BATCH_COMPLETE', batch_dir, flush=True)


if __name__ == '__main__':
    main()
