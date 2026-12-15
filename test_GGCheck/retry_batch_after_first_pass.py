"""After a completed quick pass, retry its timed-out models with more time."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pid', type=int)
    parser.add_argument('created', type=float)
    parser.add_argument('batch_dir', type=Path)
    args = parser.parse_args()
    try:
        process = psutil.Process(args.pid)
        if abs(process.create_time() - args.created) > .01:
            return
        while process.is_running():
            time.sleep(10)
    except psutil.NoSuchProcess:
        pass
    batch = args.batch_dir.resolve()
    root = Path(__file__).resolve().parent
    if not batch.is_relative_to((root / 'benchmark_runs').resolve()):
        raise ValueError('Batch directory outside benchmark_runs')
    records = json.loads((batch / 'records.json').read_text(encoding='utf-8'))
    # A deliberately interrupted first pass must not be restarted implicitly.
    if any(row.get('state') in ('等待', '运行中') for row in records):
        return
    if not any(row.get('state') == '超时' for row in records):
        return
    log = (batch / 'long_retry.log').open('ab')
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)
    try:
        subprocess.Popen([sys.executable, '-u', str(root / 'run_benchmark_batch.py'),
                          '--resume', str(batch), '--retry-timeouts', '--timeout', '3600'],
                         stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    finally:
        log.close()


if __name__ == '__main__':
    main()
