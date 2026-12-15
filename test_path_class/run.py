"""PRT saved-toolpath classification through the existing NX exporter."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
import re

from PySide6 import QtCore, QtGui, QtWidgets
from classify import classify_export
from visual import PathView, read_bodies, CATEGORIES, COLORS, category_for
from fixed_registration import derive_fixed_frame


NX_EXPORT = Path(r'D:\强瑞工作\4090Proj\Proj\tests\test_filling_path\Cut_By_Feature_Solid\tests\simulation_server\sim_server\nx_reader\nx_export.py')
SIMULATION_ROOT = NX_EXPORT.parent.parent.parent
WEB_LIBRARY = SIMULATION_ROOT.parent / 'simulation_onWeb' / 'data' / 'library'
DEFAULT_SAMPLE = Path(r'D:\强瑞工作\根据特征生成刀路\测试\stl6bkpyy-dkzj-025_stp.prt')


def is_browser_fixture(path):
    """Identify the simulation browser's text placeholders, not real PRTs."""
    try:
        with Path(path).open('rb') as stream:
            return stream.read(128).startswith(b'isolated browser fixture ')
    except OSError:
        return False


def available_samples():
    """Find local sample PRTs without modifying the simulation service."""
    paths = [DEFAULT_SAMPLE]
    paths.extend(sorted((SIMULATION_ROOT / 'artifacts' / 'synced-native-tasks').glob('*.prt')))
    paths.extend(sorted(WEB_LIBRARY.glob('*/source.prt')))
    seen, result = set(), []
    for path in paths:
        if not path.is_file() or is_browser_fixture(path):
            continue
        key = os.path.normcase(str(path.resolve()))
        if key not in seen:
            seen.add(key)
            result.append(path.resolve())
    return result


class Worker(QtCore.QThread):
    done = QtCore.Signal(object)
    def __init__(self, source, journal):
        super().__init__()
        self.source, self.journal = source, journal

    def run(self):
        try:
            path = Path(self.source)
            if path.is_dir():
                result = classify_export(path)
                result['display_bodies'], result['body_warnings'] = read_bodies(path, result)
            else:
                if not path.is_file() or path.suffix.lower() != '.prt':
                    raise ValueError('请选择 PRT 文件或已有 NX 导出目录')
                if is_browser_fixture(path):
                    raise ValueError('\u8be5\u6587\u4ef6\u662f\u4eff\u771f\u9875\u9762\u7684\u6d4f\u89c8\u5668\u6d4b\u8bd5\u5360\u4f4d\u6587\u4ef6\uff0c\u4e0d\u662f NX PRT\uff1b\u8bf7\u9009\u62e9\u771f\u5b9e\u7684 PRT \u6587\u4ef6\u3002')
                if not NX_EXPORT.is_file():
                    raise FileNotFoundError('找不到指定的 NX 导出脚本：' + str(NX_EXPORT))
                exe = self.journal or shutil.which('run_journal.exe')
                if not exe or not Path(exe).is_file():
                    raise FileNotFoundError('找不到 run_journal.exe，请在界面选择 NX 安装目录中的程序')
                with tempfile.TemporaryDirectory(prefix='nx_path_class_') as tmp:
                    proc = subprocess.run([exe, str(NX_EXPORT), '-args', str(path.resolve()), tmp],
                        capture_output=True, timeout=300, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                    log = (proc.stdout+b'\n'+proc.stderr).decode('gb18030', errors='replace')
                    manifest = Path(tmp)/'manifest.json'
                    valid_shutdown = proc.returncode == 0
                    if proc.returncode == 1 and manifest.is_file():
                        marker = re.search(r'^PRT_EXPORT_OK (\d+) operations, (\d+) part bodies\s*$', log, re.MULTILINE)
                        if marker:
                            data = json.loads(manifest.read_text(encoding='utf-8'))
                            valid_shutdown = (data.get('schema') == 1 and data.get('scene_layout_revision') == 5
                                and len(data.get('operations', [])) == int(marker[1]) and len(data.get('bodies', {})) == int(marker[2]))
                    if not manifest.is_file() or not valid_shutdown:
                        if 'NX STL export errors:' in log and '1570104' in log:
                            raise RuntimeError(
                                'NX 工件辅助网格导出失败（错误 1570104）。'
                                '该实体的网格可能不完整，无法可靠配准和检测；'
                                '请检查 PRT 中的工件几何。\n\nNX 原始日志：\n' + log[-5000:])
                        raise RuntimeError('NX 导出失败：\n'+log[-5000:])
                    result = classify_export(tmp)
                    result['display_bodies'], result['body_warnings'] = read_bodies(tmp, result)
            try:
                result['fixed_frame'] = derive_fixed_frame(result, result['display_bodies'])
                result['frame_warning'] = '' if result['fixed_frame'] else '该模型没有可用的二夹参考层，显示原始 PRT 布局。'
            except Exception as exc:
                result['fixed_frame'] = None
                result['frame_warning'] = '固定工件配准失败，显示原始 PRT 布局：' + str(exc)
            self.done.emit(('ok', result))
        except Exception:
            self.done.emit(('error', traceback.format_exc()))


class MotionTable(QtCore.QAbstractTableModel):
    headers = ['工序', '行号', '类型', '快速移动', '起点 / mm', '终点 / mm', '圆弧参数']
    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []

    def set_rows(self, rows):
        self.beginResetModel(); self.rows = rows; self.endResetModel()

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if role == QtCore.Qt.ItemDataRole.DisplayRole and orientation == QtCore.Qt.Orientation.Horizontal:
            return self.headers[section]
        return None

    def data(self, index, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or role != QtCore.Qt.ItemDataRole.DisplayRole:
            return None
        operation, m = self.rows[index.row()]
        col = index.column()
        if col == 0: return operation
        if col == 1: return str(m.get('line', ''))
        if col == 2: return m.get('kind', '')
        if col == 3: return '是' if m.get('rapid') else '否'
        if col in (4,5):
            p = m.get('start' if col == 4 else 'end')
            return ', '.join(f'{v:.4f}' for v in p) if p is not None else '—'
        extra = {k:m[k] for k in ('radius','angle_degrees','axial_change','z_axis_parallel','repeats') if k in m}
        return json.dumps(extra, ensure_ascii=False) if extra else '—'


class Window(QtWidgets.QMainWindow):
    def __init__(self, settings_path=None):
        super().__init__()
        self.setWindowTitle('PRT 刀路分类')
        self.resize(1250, 780)
        self.worker = None
        self.result = None
        self.active_category = '全部'
        self.selected_ops = []
        settings_file = str(settings_path or (Path(__file__).resolve().parent / '.path_class_settings.ini'))
        self.settings = QtCore.QSettings(settings_file, QtCore.QSettings.Format.IniFormat)
        widget = QtWidgets.QWidget(); self.setCentralWidget(widget)
        layout = QtWidgets.QVBoxLayout(widget)
        samples_row = QtWidgets.QHBoxLayout(); layout.addLayout(samples_row)
        samples_row.addWidget(QtWidgets.QLabel('仿真服务样例'))
        self.samples = QtWidgets.QComboBox(); samples_row.addWidget(self.samples, 1)
        self.samples.addItem('选择已发现的 PRT 样例', '')
        for sample in available_samples():
            label = sample.parent.name if sample.name.lower() == 'source.prt' else sample.name
            self.samples.addItem(label, str(sample))
            self.samples.setItemData(self.samples.count()-1, str(sample), QtCore.Qt.ItemDataRole.ToolTipRole)
        self.samples.activated.connect(self.choose_sample)
        row = QtWidgets.QHBoxLayout(); layout.addLayout(row)
        self.source = QtWidgets.QLineEdit(); self.source.setPlaceholderText('PRT 文件，或包含 manifest.json 与 CLSF 的导出目录')
        row.addWidget(self.source, 1)
        for label, method in [('选择 PRT', self.choose_prt), ('选择导出目录', self.choose_folder)]:
            button = QtWidgets.QPushButton(label); button.clicked.connect(method); row.addWidget(button)
        self.start_button = QtWidgets.QPushButton('读取并分类'); self.start_button.clicked.connect(self.start); row.addWidget(self.start_button)
        self.status = QtWidgets.QLabel('选择工艺树节点以显示刀路；分类以工序 MCS 为准。')
        layout.addWidget(self.status)
        split = QtWidgets.QSplitter(); layout.addWidget(split, 1)
        tree_panel = QtWidgets.QWidget(); tree_layout = QtWidgets.QVBoxLayout(tree_panel)
        tree_layout.setContentsMargins(0,0,0,0); split.addWidget(tree_panel)
        tree_header = QtWidgets.QHBoxLayout(); tree_layout.addLayout(tree_header)
        title = QtWidgets.QLabel('工艺树'); title.setStyleSheet('font-size: 15px; font-weight: 600;'); tree_header.addWidget(title); tree_header.addStretch()
        expand = QtWidgets.QToolButton(); expand.setText('展开'); expand.clicked.connect(lambda: self.ops.expandAll()); tree_header.addWidget(expand)
        collapse = QtWidgets.QToolButton(); collapse.setText('收起'); collapse.clicked.connect(lambda: self.ops.collapseAll()); tree_header.addWidget(collapse)
        self.tree_search = QtWidgets.QLineEdit(); self.tree_search.setPlaceholderText('搜索工序或工艺组'); self.tree_search.setClearButtonEnabled(True); tree_layout.addWidget(self.tree_search)
        self.ops = QtWidgets.QTreeWidget(); self.ops.setHeaderLabels(['名称','刀路条目']); self.ops.setMinimumWidth(220)
        self.ops.setAlternatingRowColors(True); self.ops.setUniformRowHeights(True); self.ops.setIndentation(18)
        self.ops.setStyleSheet('QTreeWidget::item { height: 27px; } QTreeWidget::item:selected { background: #dbeafe; color: #173b70; }')
        self.ops.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.ops.setToolTip('点击查看节点；勾选多个工序可同时显示刀路。')
        self.ops.header().setStretchLastSection(False); self.ops.header().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.ops.header().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.ops.currentItemChanged.connect(self.show_operation); tree_layout.addWidget(self.ops,1)
        self.tree_change_timer = QtCore.QTimer(self); self.tree_change_timer.setSingleShot(True)
        self.tree_change_timer.setInterval(0); self.tree_change_timer.timeout.connect(self.refresh_checked)
        self.ops.itemChanged.connect(lambda *_: self.tree_change_timer.start())
        self.tree_search.textChanged.connect(self.filter_tree)
        right = QtWidgets.QWidget(); right_layout = QtWidgets.QVBoxLayout(right); split.addWidget(right)
        split.setStretchFactor(0, 0); split.setStretchFactor(1, 1); split.setSizes([250, 1000])
        filter_row = QtWidgets.QHBoxLayout()
        self.summary = QtWidgets.QLabel(); self.summary.setWordWrap(False); filter_row.addWidget(self.summary, 1)
        self.category_values = ['全部', *CATEGORIES]
        self.category_combo = QtWidgets.QComboBox(); self.category_combo.setMinimumWidth(155); self.category_combo.setMaximumWidth(215)
        self.category_combo.setMinimumContentsLength(12)
        self.category_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.category_combo.setToolTip('按刀路类型筛选显示；下拉项中显示各类段数。')
        for category in self.category_values:
            self.category_combo.addItem(category, category)
            rgb = COLORS.get(category, (100,116,139))
            self.category_combo.setItemData(self.category_combo.count()-1, QtGui.QColor(*rgb), QtCore.Qt.ItemDataRole.ForegroundRole)
        filter_row.addWidget(QtWidgets.QLabel('刀路类型'))
        filter_row.addWidget(self.category_combo)
        right_layout.addLayout(filter_row)
        self.view = PathView(); right_layout.addWidget(self.view, 3)
        self.view.filterChanged.connect(self.refresh_filters)
        self.category_combo.currentIndexChanged.connect(self.category_changed)
        self.table = QtWidgets.QTableView(); self.table_model = MotionTable(self.table); self.table.setModel(self.table_model)
        self.table.setToolTip('双击记录查看原始 CLSF。')
        self.table.doubleClicked.connect(self.show_source_records)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True); self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Interactive)
        for col, width in enumerate((150,65,110,70,165,165,180)): self.table.setColumnWidth(col,width)
        self.table.horizontalHeader().setStretchLastSection(True); right_layout.addWidget(self.table, 1)
        self.warnings = QtWidgets.QPlainTextEdit(); self.warnings.setReadOnly(True); self.warnings.setMaximumHeight(70); self.warnings.hide(); right_layout.addWidget(self.warnings)
        self.selection_warnings = []
        self.view.problemsChanged.connect(self.show_display_warnings)
        self.source.textChanged.connect(self.invalidate_source)
        previous = str(self.settings.value('last_source', ''))
        initial = previous if previous and Path(previous).exists() else str(DEFAULT_SAMPLE) if DEFAULT_SAMPLE.is_file() else (str(available_samples()[0]) if available_samples() else '')
        if initial:
            self.source.setText(initial)
            index = self.samples.findData(initial)
            if index >= 0:
                self.samples.setCurrentIndex(index)

    def choose_sample(self, index):
        value = self.samples.itemData(index)
        if value:
            self.source.setText(value)

    def filter_tree(self, text):
        query = text.strip().casefold()
        def visit(item, ancestor_match=False):
            own_match = bool(query) and query in item.text(0).casefold()
            children_match = [visit(item.child(i), ancestor_match or own_match) for i in range(item.childCount())]
            match = not query or ancestor_match or own_match or any(children_match)
            item.setHidden(not match)
            if query and any(children_match): item.setExpanded(True)
            return match
        for i in range(self.ops.topLevelItemCount()): visit(self.ops.topLevelItem(i))

    def refresh_checked(self):
        if self.result is not None:
            self.show_operation(self.ops.currentItem())

    def show_display_warnings(self, problems):
        warnings = self.selection_warnings + list(problems)
        self.warnings.setPlainText('\n'.join(warnings[:100]))
        self.warnings.setVisible(bool(warnings))

    def category_changed(self, index):
        category = self.category_combo.itemData(index)
        if category:
            self.select_category(category)

    def select_category(self, category):
        self.active_category = category
        self.view.set_filter(category)

    def show_source_records(self, index):
        if not index.isValid() or not 0 <= index.row() < len(self.table_model.rows):
            return
        name, motion = self.table_model.rows[index.row()]
        dialog = QtWidgets.QDialog(self); dialog.setWindowTitle(f'原始 CLSF · {name}')
        dialog.resize(720, 500); layout = QtWidgets.QVBoxLayout(dialog)
        layout.addWidget(QtWidgets.QLabel(f'{motion.get("kind", "")} · 原始 CLSF 记录'))
        text = QtWidgets.QPlainTextEdit(); text.setReadOnly(True)
        records = []
        if motion.get('circle_source'): records.append(motion['circle_source'])
        records.append(f"{motion.get('line', '')}: {motion.get('source', '')}")
        text.setPlainText('\n'.join(records))
        layout.addWidget(text); dialog.exec()

    def refresh_filters(self):
        from collections import Counter
        rows = [(op.get('name') or op.get('identifier') or '', m)
                for op in self.selected_ops for m in op.get('motions', [])
                if self.view.show_rapid.isChecked() or not m.get('rapid')]
        counts = Counter(category_for(m.get('kind','')) for _, m in rows)
        for index, category in enumerate(self.category_values):
            count = len(rows) if category == '全部' else counts[category]
            self.category_combo.setItemText(index, f'{category}  {count}')
        shown = rows if self.active_category == '全部' else [(name,m) for name,m in rows if category_for(m.get('kind','')) == self.active_category]
        self.table_model.set_rows(shown)
        extra = '包含快速移动' if self.view.show_rapid.isChecked() else '已隐藏快速移动'
        if self.view.show_connected.isChecked(): extra += '  ·  首尾相连着色'
        self.summary.setText(f'工序 {len(self.selected_ops)} 个  ·  显示 {len(shown)} 条  ·  ' + extra)

    def invalidate_source(self, *_):
        if self.result is not None:
            self.result = None
            self.status.setText('输入已改变；请重新读取分类。')

    def choose_prt(self):
        p,_ = QtWidgets.QFileDialog.getOpenFileName(self,'选择 PRT','','NX PRT (*.prt)')
        if p: self.source.setText(p)
    def choose_folder(self):
        p = QtWidgets.QFileDialog.getExistingDirectory(self,'选择 NX 导出目录')
        if p: self.source.setText(p)
    def start(self):
        if self.worker: return
        source = self.source.text().strip()
        if not source: self.status.setText('请选择输入'); return
        self.result = None; self.start_button.setEnabled(False); self.ops.clear(); self.table_model.set_rows([]); self.view.set_selection([], {}); self.view.has_camera = False
        self.selected_ops = []
        self.summary.clear()
        self.warnings.clear()
        self.warnings.hide()
        self.status.setText('正在读取；PRT 会调用 NX 导出已保存刀路，可能需要几分钟。')
        self.worker = Worker(source, '')
        self.worker.done.connect(self.complete); self.worker.finished.connect(self.finished); self.worker.start()
    def complete(self, payload):
        state, data = payload
        if state != 'ok': self.status.setText('读取失败'); self.warnings.setPlainText(data); self.warnings.show(); return
        if self.worker and self.source.text().strip() != self.worker.source:
            self.status.setText('读取期间输入已改变；结果已丢弃，请重新读取。'); return
        self.result = data
        self.settings.setValue('last_source', self.source.text().strip())
        self.settings.sync()
        self.by_id = {op['identifier']:op for op in data['operations']}
        blocker = QtCore.QSignalBlocker(self.ops)
        def add(node, parent=None):
            op = self.by_id.get(node.get('operation_id'))
            count = len(op.get('motions', [])) if op else 0
            item = QtWidgets.QTreeWidgetItem([str(node.get('name','')), str(count) if op else ''])
            if parent is None: self.ops.addTopLevelItem(item)
            else: parent.addChild(item)
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, node.get('operation_id'))
            flags = item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable
            if not op and node.get('children'):
                flags |= QtCore.Qt.ItemFlag.ItemIsAutoTristate
            item.setFlags(flags); item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
            if op and op.get('error'):
                item.setForeground(0, QtGui.QBrush(QtGui.QColor('#ba3333')))
                item.setToolTip(0, str(op['error']))
            for child in node.get('children',[]): add(child,item)
            if not op and item.childCount():
                total = sum(int(item.child(i).text(1) or '0') for i in range(item.childCount()))
                item.setText(1, str(total))
            return item
        if data.get('tree'):
            root = add(data['tree']); root.setExpanded(True)
            if root.childCount(): root.child(0).setExpanded(True)
        else:
            for op in data['operations']: add({'name':op['name'], 'operation_id':op['identifier']})
        del blocker
        self.filter_tree(self.tree_search.text())
        self.status.setText(f"工序 {len(data['operations'])} 个；" + ('已按仿真服务固定工件规则配准。' if data.get('fixed_frame') else data.get('frame_warning','原始 PRT 布局。')))
        def first_operation(node):
            if node.data(0, QtCore.Qt.ItemDataRole.UserRole) in self.by_id:
                return node
            for i in range(node.childCount()):
                found = first_operation(node.child(i))
                if found is not None: return found
        for i in range(self.ops.topLevelItemCount()):
            first = first_operation(self.ops.topLevelItem(i))
            if first is not None:
                parent = first.parent()
                while parent is not None:
                    parent.setExpanded(True); parent = parent.parent()
                self.ops.setCurrentItem(first); break
    def finished(self):
        worker = self.worker; self.worker = None; self.start_button.setEnabled(True); worker.deleteLater()
    def show_operation(self, item, previous=None):
        if self.result is None or item is None: return
        def descendants(node):
            key = node.data(0, QtCore.Qt.ItemDataRole.UserRole)
            found = [self.by_id[key]] if key in self.by_id else []
            for i in range(node.childCount()): found.extend(descendants(node.child(i)))
            return found
        def checked(node):
            key = node.data(0, QtCore.Qt.ItemDataRole.UserRole)
            found = [self.by_id[key]] if key in self.by_id and node.checkState(0) == QtCore.Qt.CheckState.Checked else []
            for i in range(node.childCount()): found.extend(checked(node.child(i)))
            return found
        explicit = []
        for i in range(self.ops.topLevelItemCount()): explicit.extend(checked(self.ops.topLevelItem(i)))
        selected = explicit if explicit else descendants(item)
        self.selected_ops = selected
        self.selection_warnings = ([self.result['frame_warning']] if self.result.get('frame_warning') else []) + self.result.get('body_warnings', []) + [str(op['error']) for op in selected if op.get('error')] + [w for op in selected for w in op.get('warnings', [])]
        self.view.set_selection(selected,self.result.get('display_bodies',{}),self.result.get('fixed_frame'))
        self.refresh_filters()
    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():
            QtWidgets.QMessageBox.information(self,'正在读取','请等待 NX 读取完成后再关闭窗口。'); event.ignore(); return
        self.view.viewer.GetRenderWindow().Finalize(); event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv); w = Window(); w.show(); return app.exec()


if __name__ == '__main__':
    sys.exit(main())
