"""Interactive BRep interference laboratory. Run with python run.py."""
import sys
import traceback
from pathlib import Path

import cadquery as cq
from PySide6 import QtCore, QtWidgets
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkRenderer
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals
import vtkmodules.vtkRenderingOpenGL2  # register OpenGL backend
import vtkmodules.vtkInteractionStyle  # register interaction styles

from brep_cases import CASES, interference_status, measure


def actor_for_shape(shape, color, opacity=1.0):
    """Tessellation is for display only; measurements use the original BReps."""
    vertices, triangles = shape.tessellate(0.02, 0.08)
    if not triangles:
        return None
    points = vtkPoints()
    for v in vertices:
        points.InsertNextPoint(v.x, v.y, v.z)
    cells = vtkCellArray()
    for tri in triangles:
        cells.InsertNextCell(3)
        for index in tri:
            cells.InsertCellPoint(index)
    data = vtkPolyData()
    data.SetPoints(points)
    data.SetPolys(cells)
    normals = vtkPolyDataNormals()
    normals.SetInputData(data)
    normals.SplittingOff()
    normals.ComputePointNormalsOn()
    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(opacity)
    actor.GetProperty().SetInterpolationToPhong()
    return actor


def actor_for_brep_edges(shape):
    """Draw BRep topological edges sampled for display, not mesh edges."""
    points = vtkPoints()
    lines = vtkCellArray()
    for edge in shape.Edges():
        if edge.Length() <= 1e-12:
            continue
        samples, _ = edge.sample(.02)
        if len(samples) < 2:
            continue
        lines.InsertNextCell(len(samples))
        for p in samples:
            lines.InsertCellPoint(points.InsertNextPoint(p.x, p.y, p.z))
    if not lines.GetNumberOfCells():
        return None
    data = vtkPolyData()
    data.SetPoints(points)
    data.SetLines(lines)
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(data)
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(.12, .14, .18)
    actor.GetProperty().SetLineWidth(2)
    return actor


class Window(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('BRep 干涉检测实验')
        self.resize(1400, 850)
        self.imported = [None, None]
        self.actors = {}
        self.edge_actors = {}
        self.last_scene = None
        self.recompute_timer = QtCore.QTimer(self)
        self.recompute_timer.setSingleShot(True)
        self.recompute_timer.setInterval(100)
        self.recompute_timer.timeout.connect(self.run_case)
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        main = QtWidgets.QHBoxLayout(root)
        controls = QtWidgets.QVBoxLayout()
        main.addLayout(controls, 0)
        self.viewer = QVTKRenderWindowInteractor(root)
        main.addWidget(self.viewer, 1)
        self.renderer = vtkRenderer()
        self.renderer.SetBackground(.91, .94, .97)
        self.viewer.GetRenderWindow().AddRenderer(self.renderer)

        self.scenario = QtWidgets.QComboBox()
        for key, case in CASES.items():
            self.scenario.addItem(case.name, key)
        self.scenario.addItem('导入两份 STEP', 'import')
        self.scenario.currentIndexChanged.connect(self.mode_changed)
        controls.addWidget(QtWidgets.QLabel('测试场景'))
        controls.addWidget(self.scenario)
        self.description = QtWidgets.QLabel()
        self.description.setWordWrap(True)
        self.description.setMaximumWidth(330)
        controls.addWidget(self.description)
        self.import_buttons = []
        for index in range(2):
            button = QtWidgets.QPushButton(f'选择 STEP {"AB"[index]}')
            button.clicked.connect(lambda checked=False, i=index: self.load_step(i))
            controls.addWidget(button)
            self.import_buttons.append(button)

        form = QtWidgets.QFormLayout()
        self.gap = QtWidgets.QDoubleSpinBox()
        self.gap.setDecimals(9)
        self.gap.setRange(-1, 1)
        self.gap.setSingleStep(.000001)
        self.gap.setValue(.001)
        form.addRow('有符号间隙 / mm', self.gap)
        self.gap_label = form.labelForField(self.gap)
        self.fuzzy = QtWidgets.QDoubleSpinBox()
        self.fuzzy.setDecimals(9)
        self.fuzzy.setRange(0, 1)
        self.fuzzy.setSingleStep(.000001)
        form.addRow('额外 fuzzy / mm', self.fuzzy)
        controls.addLayout(form)
        controls.addWidget(QtWidgets.QLabel('拖动调整间隙'))
        self.slider_range = QtWidgets.QComboBox()
        for value in (0.0001, 0.001, 0.01, 0.1, 1.0):
            self.slider_range.addItem(f'±{value:g} mm（步长 {value / 1000:g} mm）', value)
        self.slider_range.setCurrentIndex(2)
        controls.addWidget(self.slider_range)
        self.gap_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.gap_slider.setRange(-1000, 1000)
        self.gap_slider.setTracking(True)
        controls.addWidget(self.gap_slider)
        self.slider_range.currentIndexChanged.connect(self.sync_slider)
        self.gap_slider.valueChanged.connect(self.slider_changed)
        self.gap.valueChanged.connect(self.gap_changed)
        self.sync_slider()
        self.hint = QtWidgets.QLabel()
        self.hint.setWordWrap(True)
        self.hint.setMaximumWidth(330)
        controls.addWidget(self.hint)
        self.calculate = QtWidgets.QPushButton('计算并显示')
        self.calculate.clicked.connect(self.run_case)
        controls.addWidget(self.calculate)
        self.sweep = QtWidgets.QPushButton('运行间隙扫描')
        self.sweep.clicked.connect(self.run_sweep)
        controls.addWidget(self.sweep)
        buttons = QtWidgets.QHBoxLayout()
        self.visibility = {}
        for key, label in [('a', '物体 A'), ('b', '物体 B'), ('common', '公共体')]:
            box = QtWidgets.QCheckBox(label)
            box.setChecked(True)
            box.toggled.connect(self.update_visibility)
            buttons.addWidget(box)
            self.visibility[key] = box
        controls.addLayout(buttons)
        self.show_edges = QtWidgets.QCheckBox('显示 BRep 边线')
        self.show_edges.setChecked(True)
        self.show_edges.toggled.connect(self.update_visibility)
        controls.addWidget(self.show_edges)
        fit = QtWidgets.QPushButton('适合窗口')
        fit.clicked.connect(self.fit)
        controls.addWidget(fit)
        self.status = QtWidgets.QLabel('是否干涉：待计算')
        self.status.setWordWrap(True)
        self.status.setStyleSheet('font-weight: bold; padding: 8px; background: #edf1f5;')
        controls.addWidget(self.status)
        self.output = QtWidgets.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMinimumWidth(350)
        controls.addWidget(self.output, 1)
        self.fuzzy.valueChanged.connect(self.gap_changed)
        self.viewer.Initialize()
        self.mode_changed()
        self.run_case()

    def mode_changed(self):
        key = self.scenario.currentData()
        imported = key == 'import'
        for button in self.import_buttons:
            button.setVisible(imported)
        self.gap_label.setText('B 沿 X 平移 / mm' if imported else '有符号间隙 / mm')
        self.hint.setText('滑条将物体 B 沿全局 X 方向平移，输入值不是两个任意形体的最短距离。' if imported else '间隙 > 0：分离；= 0：理论相切；< 0：理论穿透。')
        if imported:
            blocker = QtCore.QSignalBlocker(self.gap)
            self.gap.setValue(0)
            del blocker
            self.sync_slider()
        self.sweep.setEnabled(not imported)
        self.description.setText('选择两份 STEP 文件；B 可相对原坐标沿全局 X 平移。' if imported else CASES[key].description)
        if hasattr(self, 'output'):
            self.recompute_timer.stop()
            self.set_status('pending', '待计算')
            if not imported:
                self.recompute_timer.start()
            else:
                self.output.setPlainText('请选择两份 STEP 后点击“计算并显示”。')

    def sync_slider(self):
        span = self.slider_range.currentData()
        value = max(-1000, min(1000, round(self.gap.value() / span * 1000)))
        blocker = QtCore.QSignalBlocker(self.gap_slider)
        self.gap_slider.setValue(value)
        del blocker
        self.gap_slider.setToolTip('超出当前量程的输入值会显示在滑条端点；选择更大量程可覆盖它。')

    def slider_changed(self, value):
        self.gap.setValue(value * self.slider_range.currentData() / 1000)

    def gap_changed(self, _value):
        self.sync_slider()
        if hasattr(self, 'output') and (self.scenario.currentData() != 'import' or all(x is not None for x in self.imported)):
            self.set_status('pending', '参数已改变，等待计算')
            self.recompute_timer.start()

    def set_status(self, code, text):
        colors = {'interference': ('#a81420', '#ffebed'),
                  'separated': ('#176835', '#e7f7eb'),
                  'uncertain': ('#805300', '#fff2ca'),
                  'pending': ('#334155', '#edf1f5'),
                  'error': ('#a81420', '#ffebed')}
        foreground, background = colors[code]
        self.status.setText('是否干涉：' + text)
        self.status.setStyleSheet(f'font-weight: bold; padding: 8px; color: {foreground}; background: {background};')

    def load_step(self, index):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(self, '选择 STEP', '', 'STEP (*.step *.stp)')
        if not filename:
            return
        try:
            # Combine all root shapes into a compound, rather than silently
            # discarding parts of a multi-root import.
            shapes = cq.importers.importStep(filename).vals()
            if not shapes:
                raise ValueError('STEP 文件没有可用形体')
            self.imported[index] = cq.Compound.makeCompound(shapes)
            self.import_buttons[index].setText(f'{"AB"[index]}: {Path(filename).name}')
            self.set_status('pending', '输入已改变，请重新计算')
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, '导入失败', str(exc))

    def shapes(self, gap=None):
        key = self.scenario.currentData()
        if key == 'import':
            if any(x is None for x in self.imported):
                raise ValueError('请先选择两份 STEP 文件')
            return self.imported[0], self.imported[1].translate((self.gap.value(), 0, 0))
        return CASES[key].create(self.gap.value() if gap is None else gap)

    def run_case(self):
        try:
            self.recompute_timer.stop()
            self.set_status('pending', '计算中')
            self.output.setPlainText('正在计算…')
            a, b = self.shapes()
            result = measure(a, b, self.fuzzy.value())
            self.display(a, b, result)
            code, label = interference_status(result)
            self.set_status(code, label)
            text = (f"最短距离: {result['distance_mm']:.12g} mm\n"
                    f"公共体积: {result['common_volume_mm3']:.12g} mm³\n"
                    f"公共部分 (体/面/边/点): {result['common_solids']} / {result['common_faces']} / {result['common_edges']} / {result['common_vertices']}\n"
                    f"相交截线 (边/点): {result['section_edges']} / {result['section_vertices']}\n"
                    f"最近点 A: {result['point_a']}\n最近点 B: {result['point_b']}\n"
                    f"额外 fuzzy: {result['fuzzy_mm']:.9g} mm\n"
                    f"OCCT 基础混淆容差: {result['kernel_confusion_mm']:.9g} mm\n"
                    f"形体 A/B 最大拓扑容差: {result['shape_tolerance_mm']} mm\n"
                    f"计算耗时: {result['seconds']:.3f} 秒\n\n"
                    '蓝：A；橙：B；红：公共体；紫点：一组最近点。黑线表示 BRep 拓扑边（采样显示）。\n'
                    '最短距离为零不能区分相切、穿透或包含；小于内核及形体容差附近的结果需谨慎解释。显示三角网格的精度不能代表检测精度。')
            self.output.setPlainText(text)
        except Exception as exc:
            self.set_status('error', '计算失败，无法判断')
            self.output.setPlainText('计算失败，不能将失败视为无干涉：\n' + str(exc) + '\n\n' + traceback.format_exc())

    def display(self, a, b, result):
        self.renderer.RemoveAllViewProps()
        self.actors = {}
        self.edge_actors = {}
        common = result['common_shape']
        for key, shape, color, opacity in [('a', a, (.18, .48, .85), .75), ('b', b, (1., .55, .12), .75), ('common', common, (.9, .05, .12), 1.)]:
            actor = actor_for_shape(shape, color, opacity)
            if actor:
                self.actors[key] = actor
                self.renderer.AddActor(actor)
            if key in ('a', 'b'):
                edge_actor = actor_for_brep_edges(shape)
                if edge_actor:
                    self.edge_actors[key] = edge_actor
                    self.renderer.AddActor(edge_actor)
        for point in (result['point_a'], result['point_b']):
            sphere = vtkSphereSource()
            sphere.SetCenter(*point)
            sphere.SetRadius(.12)
            sphere.SetThetaResolution(20)
            sphere.SetPhiResolution(20)
            mapper = vtkPolyDataMapper()
            mapper.SetInputConnection(sphere.GetOutputPort())
            marker = vtkActor()
            marker.SetMapper(mapper)
            marker.GetProperty().SetColor(.7, .05, .8)
            self.renderer.AddActor(marker)
        self.update_visibility()
        scene = self.scenario.currentData()
        if self.last_scene != scene:
            self.fit()
        else:
            self.renderer.ResetCameraClippingRange()
            self.viewer.GetRenderWindow().Render()
        self.last_scene = scene

    def update_visibility(self):
        for key, actor in self.actors.items():
            actor.SetVisibility(self.visibility[key].isChecked())
        for key, actor in self.edge_actors.items():
            actor.SetVisibility(self.show_edges.isChecked() and self.visibility[key].isChecked())
        self.viewer.GetRenderWindow().Render()

    def fit(self):
        self.renderer.ResetCamera()
        self.viewer.GetRenderWindow().Render()

    def run_sweep(self):
        values = [0.1, 0.001, 0.00001, 0.000001, 0.0000001, 0, -0.0000001, -0.000001, -0.00001, -0.001, -0.1]
        rows = ['间隙 mm | 干涉判断 | 最短距离 mm | 公共体积 mm³ | 公共体/面/边/点 | 截线边/点']
        self.set_status('pending', '间隙扫描中；结果见下方')
        self.sweep.setEnabled(False)
        try:
            for gap in values:
                self.output.setPlainText('\n'.join(rows) + f'\n计算中: {gap:.9g} mm')
                QtWidgets.QApplication.processEvents()
                try:
                    a, b = self.shapes(gap)
                    r = measure(a, b, self.fuzzy.value())
                    status = {'interference': '是', 'separated': '否', 'uncertain': '不确定'}[interference_status(r)[0]]
                    rows.append(f"{gap:.9g} | {status} | {r['distance_mm']:.9g} | {r['common_volume_mm3']:.9g} | {r['common_solids']}/{r['common_faces']}/{r['common_edges']}/{r['common_vertices']} | {r['section_edges']}/{r['section_vertices']}")
                except Exception as exc:
                    rows.append(f'{gap:.9g} | 计算失败: {exc}')
            rows.append(f'\nfuzzy = {self.fuzzy.value():.9g} mm；扫描结果为内核实际输出，不是理论值或精度保证。')
            self.output.setPlainText('\n'.join(rows))
            self.set_status('pending', '扫描结束；逐项结果见下方')
        finally:
            self.sweep.setEnabled(self.scenario.currentData() != 'import')

    def closeEvent(self, event):
        self.viewer.GetRenderWindow().Finalize()
        super().closeEvent(event)


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = Window()
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
