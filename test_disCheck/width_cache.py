"""Persist sampled width estimates separately from GGCheck's BRep snapshot."""
import hashlib
import json
import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path


# Increase this whenever boundary selection, sampling or width semantics change.
ALGORITHM_VERSION = 3
CACHE_DIR = Path(__file__).resolve().parent / 'results'
MODES = ('mesh', 'brep')


class WidthCache:
    def __init__(self, snapshot, metadata, cache_dir=None):
        self.snapshot = Path(snapshot).resolve()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
        path_id = os.path.normcase(str(self.snapshot))
        self.path = self.cache_dir / (hashlib.sha256(path_id.encode('utf-8')).hexdigest() + '.sqlite')
        self.stamp = self._stamp()
        signature = {'path': path_id, 'stamp': self.stamp, 'metadata': metadata}
        self.signature = hashlib.sha256(json.dumps(signature, sort_keys=True, ensure_ascii=True,
                                                     separators=(',', ':')).encode('utf-8')).hexdigest()

    def _stamp(self):
        stat = self.snapshot.stat()
        return [stat.st_size, stat.st_mtime_ns]

    def _check_snapshot(self):
        if self._stamp() != self.stamp:
            raise ValueError('GGCheck 快照已变化，请重新打开距离实验后再使用缓存')

    def load(self):
        self._check_snapshot()
        result = {mode: {} for mode in MODES}
        if not self.path.is_file():
            return result
        with closing(sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            rows = db.execute('SELECT mode, result_id, width FROM widths '
                              'WHERE signature=? AND version=?',
                              (self.signature, ALGORITHM_VERSION))
            for mode, index, width in rows:
                if mode in result and width is not None and math.isfinite(width) and width >= 0:
                    result[mode][index] = width
        self._check_snapshot()
        return result

    def save(self, mode, values):
        if mode not in MODES:
            raise ValueError('未知投影方式')
        valid = [(self.signature, ALGORITHM_VERSION, mode, int(index), float(value))
                 for index, value in values.items()
                 if value is not None and math.isfinite(float(value)) and float(value) >= 0]
        if not valid:
            return 0
        self._check_snapshot()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5.)) as db:
            with db:
                db.execute('CREATE TABLE IF NOT EXISTS widths ('
                           'signature TEXT NOT NULL, version INTEGER NOT NULL, mode TEXT NOT NULL, '
                           'result_id INTEGER NOT NULL, width REAL NOT NULL, '
                           'PRIMARY KEY(signature, version, mode, result_id))')
                db.execute('DELETE FROM widths WHERE signature != ? OR version != ?',
                           (self.signature, ALGORITHM_VERSION))
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='details'").fetchone():
                    db.execute('DELETE FROM details WHERE signature != ? OR version != ?',
                               (self.signature, ALGORITHM_VERSION))
                db.executemany('INSERT OR REPLACE INTO widths VALUES (?, ?, ?, ?, ?)', valid)
                self._check_snapshot()
        return len(valid)

    def load_details(self, mode):
        if mode not in MODES or not self.path.is_file():
            return {}
        self._check_snapshot()
        result = {}
        with closing(sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='details'").fetchone():
                return result
            for index, width, payload in db.execute(
                    'SELECT w.result_id,w.width,d.payload FROM widths w JOIN details d '
                    'ON w.signature=d.signature AND w.version=d.version AND w.mode=d.mode AND w.result_id=d.result_id '
                    'WHERE w.signature=? AND w.version=? AND w.mode=?',
                    (self.signature, ALGORITHM_VERSION, mode)):
                detail = json.loads(payload)
                if detail.get('value') == width:
                    result[index] = detail
        self._check_snapshot()
        return result

    def save_details(self, mode, details):
        self.save(mode, {index: data['value'] for index, data in details.items()})
        if not details:
            return
        self._check_snapshot()
        with closing(sqlite3.connect(self.path, timeout=5.)) as db:
            with db:
                db.execute('CREATE TABLE IF NOT EXISTS details ('
                           'signature TEXT NOT NULL, version INTEGER NOT NULL, mode TEXT NOT NULL, '
                           'result_id INTEGER NOT NULL, payload TEXT NOT NULL, '
                           'PRIMARY KEY(signature, version, mode, result_id))')
                db.execute('DELETE FROM details WHERE signature != ? OR version != ?',
                           (self.signature, ALGORITHM_VERSION))
                db.executemany('INSERT OR REPLACE INTO details VALUES (?, ?, ?, ?, ?)', [
                    (self.signature, ALGORITHM_VERSION, mode, int(index),
                     json.dumps(data, ensure_ascii=False)) for index, data in details.items()])
                self._check_snapshot()
