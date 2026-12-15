"""Interactive fixed-axis BRep cutter sweep experiment."""
import sys
import traceback
from dataclasses import replace

import cadquery as cq
from PySide6 import QtCore, QtWidgets
from camera_view import SweepInteractor
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkRenderer
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location
import vtkmodules.vtkRenderingOpenGL2
import vtkmodules.vtkInteractionStyle

from sweep_engine import Path, Tool, build_sweep, sample_path, path_length


def surface_actor(shape, color, opacity):
    vertices, triangles = shape.tessellate(.04, .10)
    if not triangles:
        return None
    points = vtkPoints()
    for v in vertices:
        points.InsertNextPoint(v.x, v.y, v.z)
    cells = vtkCellArray()
    for triangle in triangles:
        cells.InsertNextCell(3)
        for i in triangle:
            cells.InsertCellPoint(i)
    data = vtkPolyData()
    data.SetPoints(points)
    data.SetPolys(cells)
    normal = vtkPolyDataNormals()
    normal.SetInputData(data)
    normal.SplittingOff()
    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(normal.GetOutputPort())
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetOpacity(opacity)
    return actor


def brep_edges_actor(shape):
    """Use existing face display triangulation to draw its BRep edges."""
    points = vtkPoints()
    lines = vtkCellArray()
    for face in shape.Faces():
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face.wrapped, location)
        if triangulation is None:
            continue
        transform = location.Transformation()
        for edge in face.Edges():
            polygon = BRep_Tool.PolygonOnTriangulation_s(edge.wrapped, triangulation, location)
            if polygon is None or polygon.NbNodes() < 2:
                continue
            lines.InsertNextCell(polygon.NbNodes())
            for i in range(1, polygon.NbNodes() + 1):
                point = triangulation.Node(polygon.Node(i)).Transformed(transform)
                lines.InsertCellPoint(points.InsertNextPoint(point.X(), point.Y(), point.Z()))
    if not lines.GetNumberOfCells():
        return None
    data = vtkPolyData()
    data.SetPoints(points)
    data.SetLines(lines)
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(data)
    mapper.SetResolveCoincidentTopologyToPolygonOffset()
    mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0, -2)
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(.08, .10, .14)
    actor.GetProperty().SetLineWidth(2)
    return actor


def path_actor(vertices, color=(.95, .18, .04)):
    points = vtkPoints()
    line = vtkCellArray()
    line.InsertNextCell(len(vertices))
    for p in vertices:
        line.InsertCellPoint(points.InsertNextPoint(*p))
    data = vtkPolyData()
    data.SetPoints(points)
    data.SetLines(line)
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(data)
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetLineWidth(4)
    return actor


class Worker(QtCore.QThread):
    progress = QtCore.Signal(int, int)
    done = QtCore.Signal(object)

    def __init__(self, tool, path, step):
        super().__init__()
        self.tool, self.path, self.step = tool, path, step

    def run(self):
        try:
            result = build_sweep(self.tool, self.path, self.step,
                                 progress=self.progress.emit,
                                 cancelled=self.isInterruptionRequested)
            if self.isInterruptionRequested():
                raise InterruptedError('已取消')
            result['path_parameters'] = self.path
            self.done.emit(('ok', result))
        except InterruptedError:
            self.done.emit(('cancel', None))
        except NotImplementedError as exc:
            self.done.emit(('unsupported', str(exc)))
        except Exception:
            self.done.emit(('error', traceback.format_exc()))


class Window(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('固定刀轴 BRep 刀具扫掠实验')
        self.resize(1450, 880)
        self.result = None
        self.worker = None
        self.actors = {}
        self.edge_actors = {}
        self._construction_view_active = False
        self._tool_visible_before_demo = False
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QHBoxLayout(root)
        panel = QtWidgets.QVBoxLayout()
        layout.addLayout(panel)
        self.renderer = vtkRenderer()
        self.renderer.SetBackground(.91, .94, .97)
        self.renderer.GetActiveCamera().ParallelProjectionOn()
        self.viewer = SweepInteractor(root, self.renderer)
        layout.addWidget(self.viewer, 1)
        self.viewer.GetRenderWindow().AddRenderer(self.renderer)

        form = QtWidgets.QFormLayout()
        panel.addLayout(form)
        self.tool = QtWidgets.QComboBox()
        for name, key in [('平底刀', 'flat'), ('尖头刀', 'point'), ('球头刀', 'ball'), ('圆鼻刀', 'bull')]:
            self.tool.addItem(name, key)
        form.addRow('刀具', self.tool)
        self.path = QtWidgets.QComboBox()
        for name, key in [('水平直线', 'line'), ('水平圆弧', 'arc'), ('斜向直线', 'diagonal'), ('螺旋下降', 'helix')]:
            self.path.addItem(name, key)
        form.addRow('刀路', self.path)
        circle = QtWidgets.QPushButton('整圆 360°')
        circle.clicked.connect(self.set_full_circle)
        form.addRow('圆弧快捷设置', circle)
        self.inputs = {}
        for key, name, default, low, high in [
            ('tool_radius', '刀具半径 / mm', 3., .01, 1000),
            ('height', '刀具高度 / mm', 10., .01, 1000),
            ('cone_height', '尖头高度 / mm', 3., .001, 1000),
            ('corner', '圆鼻半径 / mm', .8, .001, 1000),
            ('length', '直线水平长度 / mm', 12., .01, 10000),
            ('path_radius', '圆弧半径 / mm', 8., .01, 10000),
            ('angle', '圆弧角度 / °', 90., -360., 360.),
            ('drop', '下降量 / mm', 3., 0., 10000),
            ('turns', '螺旋圈数', 1., .01, 100),
        ]:
            widget = QtWidgets.QDoubleSpinBox()
            widget.setDecimals(4)
            widget.setRange(low, high)
            widget.setValue(default)
            form.addRow(name, widget)
            self.inputs[key] = widget
        self.projected = QtWidgets.QCheckBox('投影到最低高度（简化）')
        self.projected.setChecked(False)
        self.projected.setToolTip('勾选后计算的是最低高度处的圆弧，不是真实螺旋下降扫掠体。')
        form.addRow('螺旋处理', self.projected)
        self.tool.currentIndexChanged.connect(self.update_fields)
        self.path.currentIndexChanged.connect(self.update_fields)
        self.projected.toggled.connect(self.update_fields)

        actions = QtWidgets.QHBoxLayout()
        self.calculate = QtWidgets.QPushButton('生成扫掠体')
        self.calculate.clicked.connect(self.start)
        self.cancel = QtWidgets.QPushButton('取消')
        self.cancel.clicked.connect(self.request_cancel)
        self.cancel.setEnabled(False)
        actions.addWidget(self.calculate)
        actions.addWidget(self.cancel)
        panel.addLayout(actions)
        self.progress = QtWidgets.QLabel('准备就绪')
        panel.addWidget(self.progress)
        checks = QtWidgets.QHBoxLayout()
        self.shows = {}
        for key, title in [('sweep', '扫掠体'), ('tool', '起点刀具'), ('path', '刀尖轨迹')]:
            box = QtWidgets.QCheckBox(title)
            box.setChecked(True)
            box.toggled.connect(self.visibility)
            checks.addWidget(box)
            self.shows[key] = box
        panel.addLayout(checks)
        self.show_edges = QtWidgets.QCheckBox('显示 BRep 边界')
        self.show_edges.setChecked(True)
        self.show_edges.toggled.connect(self.visibility)
        panel.addWidget(self.show_edges)
        stage_row = QtWidgets.QHBoxLayout()
        stage_row.addWidget(QtWidgets.QLabel('构造演示'))
        self.construction_stage = QtWidgets.QComboBox()
        for text, key in [('最终扫掠体', 'final'),
                          ('1. 球心圆盘', 'disk'),
                          ('2. 圆盘斜向扫掠体', 'disk_sweep'),
                          ('3. 圆角偏置体', 'rounded'),
                          ('4. 刀身扫掠体', 'shaft')]:
            self.construction_stage.addItem(text, key)
        self.construction_stage.setEnabled(False)
        self.construction_stage.currentIndexChanged.connect(self.show_construction_stage)
        stage_row.addWidget(self.construction_stage, 1)
        panel.addLayout(stage_row)
        self.construction_note = QtWidgets.QLabel('')
        self.construction_note.setWordWrap(True)
        self.construction_note.hide()
        panel.addWidget(self.construction_note)
        actions = QtWidgets.QHBoxLayout()
        fit = QtWidgets.QPushButton('适合窗口')
        fit.clicked.connect(self.fit)
        self.export = QtWidgets.QPushButton('导出扫掠体 STEP')
        self.export.clicked.connect(self.export_step)
        self.export.setEnabled(False)
        actions.addWidget(fit)
        actions.addWidget(self.export)
        panel.addLayout(actions)
        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMinimumWidth(360)
        panel.addWidget(self.report, 1)
        self.tool.currentIndexChanged.connect(self.invalidate_result)
        self.path.currentIndexChanged.connect(self.invalidate_result)
        self.projected.toggled.connect(self.invalidate_result)
        for widget in self.inputs.values():
            widget.valueChanged.connect(self.invalidate_result)
        self.path.currentIndexChanged.connect(self.preview_helix)
        self.projected.toggled.connect(self.preview_helix)
        for key in ('path_radius', 'turns', 'drop'):
            self.inputs[key].valueChanged.connect(self.preview_helix)
        self.viewer.Initialize()
        self.update_fields()

    def invalidate_result(self, *_):
        if self.result is not None:
            self.result = None
            self.construction_stage.setEnabled(False)
            self.construction_note.hide()
            self.export.setEnabled(False)
            self.progress.setText('参数已更改；当前画面是旧结果，请重新生成。')

    def update_fields(self):
        tool, path = self.tool.currentData(), self.path.currentData()
        enable = {'cone_height': tool == 'point', 'corner': tool == 'bull',
                  'length': path in ('line', 'diagonal'), 'path_radius': path in ('arc', 'helix'),
                  'angle': path == 'arc', 'drop': path in ('diagonal', 'helix'), 'turns': path == 'helix'}
        for key, on in enable.items():
            self.inputs[key].setEnabled(on)
        self.projected.setEnabled(path == 'helix')

    def set_full_circle(self):
        self.path.setCurrentIndex(self.path.findData('arc'))
        self.inputs['angle'].setValue(360.)

    def preview_helix(self, *_):
        if self.path.currentData() != 'helix' or self.worker:
            return
        _, path, _ = self.parameters()
        actual = replace(path, helix_projected=False)
        length = path_length(actual)
        points, _ = sample_path(actual, length / 200)
        self.renderer.RemoveAllViewProps()
        self.actors = {'actual_path': path_actor(points)}
        self.edge_actors = {}
        if path.helix_projected:
            projection = replace(path, helix_projected=True)
            projected, _ = sample_path(projection, path_length(projection) / 200)
            self.actors['path'] = path_actor(projected, (.47, .10, .80))
        for actor in self.actors.values():
            self.renderer.AddActor(actor)
        self.visibility()
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(0, 0, 0)
        camera.SetPosition(1, -1, 1)
        camera.SetViewUp(0, 0, 1)
        self.fit()
        self.progress.setText('轨迹预览；尚未生成扫掠体')
        self.report.setPlainText('红线：真实螺旋下降轨迹。\n'
                                 + ('紫线：最低高度投影，用于简化扫掠；不是原始螺旋。\n' if path.helix_projected else '')
                                 + '真实螺旋连续 BRep 扫掠尚未实现；投影仅为可选简化。')

    def parameters(self):
        v = {key: item.value() for key, item in self.inputs.items()}
        t = Tool(self.tool.currentData(), v['tool_radius'], v['height'], v['corner'], v['cone_height'])
        p = Path(self.path.currentData(), v['length'], v['path_radius'], v['angle'], v['drop'], v['turns'], self.projected.isChecked())
        return t, p, 1.0

    def start(self):
        if self.worker:
            return
        t, p, step = self.parameters()
        self.result = None
        self.construction_stage.setEnabled(False)
        self.construction_note.hide()
        self.renderer.RemoveAllViewProps()
        self.actors = {}
        self.edge_actors = {}
        self.viewer.GetRenderWindow().Render()
        self.export.setEnabled(False)
        self.calculate.setEnabled(False)
        self.cancel.setEnabled(True)
        self.tool.setEnabled(False)
        self.path.setEnabled(False)
        self.projected.setEnabled(False)
        for widget in self.inputs.values():
            widget.setEnabled(False)
        self.progress.setText('计算中；取消将在当前内核操作完成后生效。')
        self.report.setPlainText('正在计算 BRep…')
        self.worker = Worker(t, p, step)
        self.worker.progress.connect(lambda i, n: self.progress.setText(f'合并采样刀位 {i}/{n}'))
        self.worker.done.connect(self.completed)
        self.worker.finished.connect(self.worker_finished)
        self.worker.start()

    def request_cancel(self):
        if self.worker:
            self.worker.requestInterruption()
            self.progress.setText('正在取消；等待当前内核操作结束…')

    def completed(self, payload):
        state, value = payload
        if state != 'ok':
            self.progress.setText({'cancel': '已取消', 'unsupported': '尚未实现', 'error': '计算失败'}[state])
            self.report.setPlainText('未生成完整结果。' if state == 'cancel' else value)
            if state == 'unsupported' and self.worker.path.kind == 'helix':
                self.preview_helix_after_failure = True
            return
        self.result = value
        if self._construction_view_active:
            self._construction_view_active = False
            self.shows['tool'].setChecked(self._tool_visible_before_demo)
        self.construction_stage.blockSignals(True)
        self.construction_stage.setCurrentIndex(0)
        self.construction_stage.blockSignals(False)
        self.construction_stage.setEnabled(bool(value.get('construction')))
        self.construction_note.setVisible(bool(value.get('construction')))
        self.construction_note.setText('选择阶段查看实际 BRep；导出按钮保存最终扫掠体。')
        self.display(value)
        self.export.setEnabled(True)
        method = value['method']
        if method == 'analytic_diagonal_bull':
            detail = '连续解析 BRep：原始圆盘斜向平移后偏置圆角，再与刀身扫掠体合并；布尔容差 1e-5 mm。'
        elif method == 'analytic_diagonal':
            detail = '连续解析 BRep：分割圆柱/圆锥表面的运动轮廓，并对其直线扫掠后与端点刀具合并。'
        elif method == 'analytic_diagonal_round':
            detail = '连续解析 BRep：球头刀分解为球体和圆柱，分别沿斜线扫掠后合并。'
        else:
            detail = ('连续解析 BRep：固定刀轴，轴截面平移/旋转加端点刀具。'
                      + ('\n螺旋已投影到最低高度，仅计算投影圆弧，不是真实螺旋扫掠。' if value['projected'] else ''))
        self.report.setPlainText(f"{detail}\n\n扫掠体积：{value['volume']:.9g} mm³\n"
                                 f"起点刀具体积：{value['tool_volume']:.9g} mm³\n"
                                 f"实体数：{value['solid_count']}\n"
                                 f"轨迹显示点数：{len(value['points'])}\n"
                                 f"计算耗时：{value['seconds']:.3f} 秒\n\n"
                                 + ('蓝：投影扫掠体；橙：投影起点刀具；黑线：BRep 边界；红线：真实螺旋；紫线：投影轨迹。\n' if value['projected'] else
                                    '蓝：扫掠体；橙：起点刀具；黑线：BRep 边界；红线：实际计算使用的刀尖轨迹。\n')
                                 +
                                 '显示曲面通过三角化渲染，计算与 STEP 输出使用 BRep。')
        self.progress.setText('完成')

    def worker_finished(self):
        worker = self.worker
        self.worker = None
        self.calculate.setEnabled(True)
        self.cancel.setEnabled(False)
        self.tool.setEnabled(True)
        self.path.setEnabled(True)
        self.inputs['tool_radius'].setEnabled(True)
        self.inputs['height'].setEnabled(True)
        self.update_fields()
        worker.deleteLater()
        if getattr(self, 'preview_helix_after_failure', False):
            self.preview_helix_after_failure = False
            self.preview_helix()

    def show_construction_stage(self, *_):
        if not self.result or not self.result.get('construction'):
            return
        stage = self.construction_stage.currentData()
        if stage != 'final' and not self._construction_view_active:
            self._tool_visible_before_demo = self.shows['tool'].isChecked()
            self._construction_view_active = True
            self.shows['tool'].setChecked(False)
        elif stage == 'final' and self._construction_view_active:
            self._construction_view_active = False
            self.shows['tool'].setChecked(self._tool_visible_before_demo)
        notes = {
            'final': '圆角偏置体与刀身扫掠体合并，得到最终扫掠体。',
            'disk': '圆盘半径 = 刀具半径 - 圆角半径；圆盘高度 = 圆角半径。',
            'disk_sweep': '将原始圆盘沿整条斜直线连续平移。',
            'rounded': '对圆盘扫掠体向外偏置圆角半径，得到圆角部分的扫掠体。',
            'shaft': '圆柱刀身沿同一斜线的扫掠体。',
        }
        self.construction_note.setText(notes.get(stage, ''))
        self.display(self.result, fit_view=False)

    def display(self, result, fit_view=True):
        stage = self.construction_stage.currentData()
        shape = result.get('construction', {}).get(stage, result['shape']) if stage != 'final' else result['shape']
        self.renderer.RemoveAllViewProps()
        self.actors = {}
        self.edge_actors = {}
        start_tool = result['tool'].translate(result['points'][0])
        for key, actor in [('sweep', surface_actor(shape, (.18, .48, .85), .72)),
                           ('tool', surface_actor(start_tool, (1., .48, .08), 1.)),
                           ('path', path_actor(result['points'], (.47, .10, .80) if result['projected'] else (.95, .18, .04)))]:
            if actor:
                self.actors[key] = actor
                self.renderer.AddActor(actor)
        if result['projected']:
            path = replace(result['path_parameters'], helix_projected=False)
            points, _ = sample_path(path, path_length(path) / 200)
            actor = path_actor(points)
            self.actors['actual_path'] = actor
            self.renderer.AddActor(actor)
        for key, shape in [('sweep', shape), ('tool', start_tool)]:
            actor = brep_edges_actor(shape)
            if actor:
                self.edge_actors[key] = actor
                self.renderer.AddActor(actor)
        self.visibility()
        if fit_view:
            self.fit()
        else:
            self.renderer.ResetCameraClippingRange()
            self.viewer.GetRenderWindow().Render()

    def visibility(self):
        for key, actor in self.actors.items():
            actor.SetVisibility(self.shows['path' if key == 'actual_path' else key].isChecked())
        for key, actor in self.edge_actors.items():
            actor.SetVisibility(self.show_edges.isChecked() and self.shows[key].isChecked())
        self.viewer.GetRenderWindow().Render()

    def fit(self):
        self.renderer.ResetCamera()
        self.viewer.GetRenderWindow().Render()

    def export_step(self):
        if self.result is None:
            return
        name, _ = QtWidgets.QFileDialog.getSaveFileName(self, '导出当前扫掠体', 'sweep.step', 'STEP (*.step *.stp)')
        if name:
            try:
                cq.exporters.export(self.result['shape'], name)
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, '导出失败', str(exc))

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.request_cancel()
            self.worker.wait()
        self.viewer.GetRenderWindow().Finalize()
        super().closeEvent(event)


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = Window()
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
