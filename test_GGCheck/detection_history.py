"""Append a compact record of each user-initiated detection run."""
from datetime import datetime
from pathlib import Path


REPORT_PATH = Path(__file__).resolve().parent / '检测耗时统计.md'


def _cell(value):
    return str(value).replace('|', '\\|').replace('\r', ' ').replace('\n', ' ')


def append_detection_record(context, payload, elapsed_ms, save_message, path=None):
    rows, cancelled, error = payload
    rows = rows or []
    state = '失败' if error else '已取消' if cancelled else '完成'
    uncomputed = sum(str(row.get('status', '')).startswith('未计算') for row in rows)
    hits = sum(row.get('status') == '干涉' for row in rows)
    possible = sum(row.get('status') == '可能干涉' for row in rows)
    selected = context['selected_count']
    total = context.get('total_count')
    scope = '%d / %d' % (selected, total) if total is not None else str(selected)
    timestamp = datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')
    save = '未保存（取消或失败）' if cancelled or error else (save_message or '未知')
    cells = (timestamp, context['source'], scope, context['motion_count'], len(rows),
             uncomputed, hits, possible, '%.4f' % (elapsed_ms / 60000.), state, save)
    line = '| ' + ' | '.join(_cell(cell) for cell in cells) + ' |\n'
    destination = Path(path) if path is not None else REPORT_PATH
    with destination.open('a', encoding='utf-8', newline='') as stream:
        stream.write(line)
