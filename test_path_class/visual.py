"""VTK display of original toolpath records and NX-exported body meshes."""
import importlib.util
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtWidgets
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkRenderer
import vtkmodules.vtkRenderingOpenGL2
import vtkmodules.vtkInteractionStyle
from fixed_registration import operation_display_matrix


CLSF = Path(r'D:\强瑞工作\4090Proj\Proj\tests\test_filling_path\Cut_By_Feature_Solid\tests\simulation_server\sim_server\nx_reader\clsf.py')
spec = importlib.util.spec_from_file_location('original_nx_clsf', CLSF)
clsf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clsf)

COLORS = {'水平直线':(30,140,225), '垂直直线':(143,82,200), '斜向直线':(242,151,27),
          '圆弧':(38,175,108), '整圆':(10,130,85), '螺旋下降':(233,61,68),
          '螺旋上升':(230,90,180), '斜轴螺旋':(205,70,170), '零位移':(130,130,130), '其他':(100,116,139)}

CATEGORIES = {
    '水平直线': {'水平直线'}, '垂直直线': {'垂直直线'}, '斜向直线': {'斜向直线'},
    '圆弧': {'圆弧'}, '整圆': {'整圆'},
    '螺旋下降': {'螺旋下降'}, '其他': {'螺旋上升', '斜轴螺旋', '零位移', '循环未展开', '未能分类'},
}


def category_for(kind):
    return next((category for category, kinds in CATEGORIES.items() if kind in kinds), '其他')


LINE_KINDS = {'水平直线', '垂直直线', '斜向直线'}
CONNECTED_COLOR = (225, 35, 175)
CONNECTED_TOL = 1e-5


def connected_line_motion_indices(motions, tol=CONNECTED_TOL):
    """Return indices in same-operation runs of >=2 endpoint-connected line moves."""
    connected = set()
    run = []
    previous_end = None

    def finish_run():
        if len(run) >= 2:
            connected.update(run)

    for index, motion in enumerate(motions):
        if motion.get('kind') not in LINE_KINDS:
            finish_run()
            run = []
            previous_end = None
            continue
        try:
            start = np.asarray(motion.get('start'), dtype=float)
            end = np.asarray(motion.get('end'), dtype=float)
            if start.shape != (3,) or end.shape != (3,) or not np.isfinite(start).all() or not np.isfinite(end).all():
                raise ValueError('invalid endpoints')
        except (TypeError, ValueError):
            finish_run()
            run = []
            previous_end = None
            continue
        if previous_end is not None and np.linalg.norm(previous_end - start) <= tol:
            run.append(index)
        else:
            finish_run()
            run = [index]
        previous_end = end
    finish_run()
    return connected


def read_bodies(folder, result):
    """Read source bodies before temp cleanup for service-compatible registration."""
    root = Path(folder).resolve()
    # Include auxiliary and hidden source bodies: the service identifies
    # duplicate stock/check geometry by comparison against those bodies.
    used = {str(key) for key in result['body_metadata']}
    used.update(str(key) for op in result['operations'] for key in op.get('body_ids', []))
    bodies, warnings = {}, []
    # Registration uses source order as its stable anchor convention.
    ordered = [str(key) for key in result['body_metadata'] if str(key) in used]
    ordered.extend(sorted(used - set(ordered)))
    for key in ordered:
        info = result['body_metadata'].get(key)
        if not info:
            warnings.append(f'实体 {key} 缺少几何记录')
            continue
        path = (root / info['file']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('实体文件路径越界')
        try:
            mesh = pv.read(str(path)).triangulate()
            mesh.points = mesh.points * float(info.get('scale', 1))
            bodies[key] = mesh
        except Exception as exc:
            warnings.append(f'实体 {key} 无法读取：{exc}')
    return bodies, warnings


def frame(msys):
    values = np.asarray(msys, dtype=float)
    if values.shape != (9,) or not np.isfinite(values).all():
        raise ValueError('缺少或无效的 MSYS')
    x, y = values[3:6], values[6:9]
    rot = np.column_stack((x, y, np.cross(x, y)))
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(rot), 1):
        raise ValueError('MSYS 不是有效刚性坐标系')
    return rot, values[:3]


def display_points(motion, rotation, origin):
    if motion.get('start') is None or motion.get('end') is None:
        return None
    start, end = np.array(motion['start']), np.array(motion['end'])
    if 'circle_parameters' in motion:
        # Reuse the original NX reader's arc convention and display tessellation.
        points = clsf.arc_points(start, end, motion['circle_parameters'], .03, motion.get('repeats', 1))
    else:
        points = np.array([start, end])
    return points @ rotation.T + origin


class SmoothInteractor(QVTKRenderWindowInteractor):
    """Camera controls matching the previous GougeCheck viewer."""
    def __init__(self, parent, renderer):
        super().__init__(parent)
        self.renderer = renderer
        self.last = None
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    def mousePressEvent(self, event):
        self.last = event.position()
        event.accept()

    def mouseReleaseEvent(self, event):
        self.last = None
        event.accept()

    def mouseMoveEvent(self, event):
        if self.last is None or not self.renderer.VisibleActorCount():
            return
        now = event.position()
        dx, dy = now.x()-self.last.x(), now.y()-self.last.y()
        self.last = now
        camera = self.renderer.GetActiveCamera()
        if (event.buttons() & (QtCore.Qt.MouseButton.MiddleButton | QtCore.Qt.MouseButton.RightButton)
                or event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier):
            focal = np.asarray(camera.GetFocalPoint()); position = np.asarray(camera.GetPosition())
            forward = focal-position; norm = np.linalg.norm(forward)
            if norm == 0: return
            forward /= norm
            right = np.cross(forward, camera.GetViewUp()); right_norm = np.linalg.norm(right)
            if right_norm == 0: return
            right /= right_norm; up = np.cross(right, forward)
            scale = (2 * camera.GetParallelScale() / max(self.height(), 1) if camera.GetParallelProjection()
                     else 2 * norm * np.tan(np.radians(camera.GetViewAngle())*.5) / max(self.height(), 1))
            movement = (-dx*right+dy*up)*scale
            camera.SetFocalPoint(*(focal+movement)); camera.SetPosition(*(position+movement))
        else:
            camera.Azimuth(-dx*.4); camera.Elevation(dy*.4); camera.OrthogonalizeViewUp()
        self.renderer.ResetCameraClippingRange()
        self.GetRenderWindow().Render()
        event.accept()

    def wheelEvent(self, event):
        camera = self.renderer.GetActiveCamera()
        factor = 1.15 ** (event.angleDelta().y()/120.)
        if camera.GetParallelProjection(): camera.SetParallelScale(camera.GetParallelScale()/factor)
        else: camera.Dolly(factor)
        self.renderer.ResetCameraClippingRange()
        self.GetRenderWindow().Render()
        event.accept()


class PathView(QtWidgets.QWidget):
    filterChanged = QtCore.Signal()
    problemsChanged = QtCore.Signal(object)
    def __init__(self):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self); layout.setContentsMargins(0,0,0,0)
        row = QtWidgets.QHBoxLayout(); layout.addLayout(row)
        row.addWidget(QtWidgets.QLabel('坐标视图'))
        self.frame_mode = QtWidgets.QComboBox(); self.frame_mode.addItem('原始 PRT 布局', 'native'); row.addWidget(self.frame_mode)
        self.show_body = QtWidgets.QCheckBox('工件'); self.show_body.setChecked(True); row.addWidget(self.show_body)
        self.show_rapid = QtWidgets.QCheckBox('显示快速移动（灰色）'); self.show_rapid.setChecked(False); row.addWidget(self.show_rapid)
        self.show_connected = QtWidgets.QCheckBox('首尾相连线（单色）'); self.show_connected.setChecked(False); row.addWidget(self.show_connected)
        self.show_connected.setToolTip('按工序顺序检查相邻直线段的终点与起点；间距不超过 1e-5 mm 且至少两段时用紫红色显示。圆弧会断开连接；不拟合曲线、不修改原始刀路。')
        reset = QtWidgets.QPushButton('适合窗口'); row.addWidget(reset); row.addStretch()
        self.renderer = vtkRenderer(); self.renderer.SetBackground(.92,.95,.98)
        self.viewer = SmoothInteractor(self, self.renderer); layout.addWidget(self.viewer,1)
        self.viewer.GetRenderWindow().SetMultiSamples(0)
        self.viewer.GetRenderWindow().SetDesiredUpdateRate(30)
        self.viewer.GetRenderWindow().AddRenderer(self.renderer)
        self.viewer.Initialize()
        self.show_body.toggled.connect(self.update_visibility); self.show_rapid.toggled.connect(self.rapid_changed); self.show_connected.toggled.connect(self.connected_changed); reset.clicked.connect(self.fit)
        self.ops = []; self.bodies = {}; self.has_camera = False
        self.fixed_frame = None; self.geometry_cache = {}
        self.filter_category = '全部'; self.line_actors = {}; self.body_actors = []
        self.frame_mode.currentIndexChanged.connect(self.change_frame)

    def change_frame(self, *_):
        self.redraw(reset=True)

    def rapid_changed(self, *_):
        self.update_visibility(); self.filterChanged.emit()

    def set_filter(self, category):
        self.filter_category = category
        self.update_visibility(); self.filterChanged.emit()

    def connected_changed(self, *_):
        self.update_visibility(); self.filterChanged.emit()

    def update_visibility(self, *_):
        for actor in self.body_actors:
            actor.SetVisibility(self.show_body.isChecked())
        for (category, rapid, connected), actor in self.line_actors.items():
            actor.SetVisibility((self.filter_category == '全部' or self.filter_category == category)
                                and (not rapid or self.show_rapid.isChecked()))
            rgb = CONNECTED_COLOR if connected and self.show_connected.isChecked() else (145,145,145) if rapid else COLORS.get(category, (200,60,60))
            actor.GetProperty().SetColor(*(v/255 for v in rgb))
        self.renderer.ResetCameraClippingRange()
        self.viewer.GetRenderWindow().Render()

    def set_selection(self, ops, bodies, fixed_frame=None):
        self.ops, self.bodies = ops, bodies
        if fixed_frame is not self.fixed_frame:
            self.fixed_frame = fixed_frame
            self.geometry_cache = {}
            blocker = QtCore.QSignalBlocker(self.frame_mode)
            self.frame_mode.clear()
            if fixed_frame:
                for layer in (1, 36):
                    if str(layer) in fixed_frame.get('display_bases', {}):
                        self.frame_mode.addItem('固定工件 · ' + ('一夹方向' if layer == 1 else '二夹方向'), str(layer))
                index = self.frame_mode.findData(str(fixed_frame.get('default_basis', 36)))
                if index >= 0: self.frame_mode.setCurrentIndex(index)
            self.frame_mode.addItem('原始 PRT 布局（不配准）', 'native')
            del blocker
        return self.redraw(reset=not self.has_camera)

    def redraw(self, *args, reset=False):
        self.renderer.RemoveAllViewProps()
        self.line_actors = {}; self.body_actors = []
        basis = self.frame_mode.currentData()
        use_fixed = bool(self.fixed_frame and basis != 'native')
        base = np.asarray(self.fixed_frame['display_bases'][str(basis)]) if use_fixed else np.eye(4)
        if use_fixed:
            instances = self.fixed_frame.get('target_instances') or [{'body_id':k, 'matrix':np.eye(4).tolist()} for k in self.fixed_frame.get('target_body_ids',[])]
            models = [(str(x['body_id']), base @ np.asarray(x['matrix'], dtype=float)) for x in instances]
        else:
            models = [(str(x), np.eye(4)) for x in {str(x) for op in self.ops for x in op.get('body_ids',[])}]
        problems = []
        for key, matrix in models:
            if key in self.bodies:
                cache_key = (key, matrix.tobytes())
                if cache_key not in self.geometry_cache:
                    mesh = self.bodies[key].copy(deep=True)
                    mesh.points = np.asarray(mesh.points) @ matrix[:3,:3].T + matrix[:3,3]
                    self.geometry_cache[cache_key] = mesh
                mapper = vtkPolyDataMapper(); mapper.SetInputData(self.geometry_cache[cache_key])
                actor = vtkActor(); actor.SetMapper(mapper); actor.GetProperty().SetColor(.68,.72,.77); actor.GetProperty().SetOpacity(.38)
                self.body_actors.append(actor); self.renderer.AddActor(actor)
            else:
                problems.append(f'固定工件实体 {key} 未加载')
        buffers = {}
        for op in self.ops:
            try:
                rotation, origin = frame(op.get('msys'))
                if use_fixed:
                    matrix = operation_display_matrix(self.fixed_frame, basis, op)
                    rotation, origin = matrix[:3,:3] @ rotation, matrix[:3,:3] @ origin + matrix[:3,3]
            except Exception as exc:
                problems.append(f"{op.get('name')}：未显示刀路，{exc}"); continue
            motions = op.get('motions', [])
            connected_indices = connected_line_motion_indices(motions)
            for motion_index, motion in enumerate(motions):
                try: path = display_points(motion, rotation, origin)
                except Exception as exc:
                    problems.append(f"{op.get('name')} 行 {motion.get('line')}: {exc}"); continue
                if path is None or len(path) < 2: continue
                category = category_for(motion['kind']); key = (category, bool(motion['rapid']), motion_index in connected_indices)
                if key not in buffers: buffers[key] = (vtkPoints(), vtkCellArray())
                points, cells = buffers[key]
                cells.InsertNextCell(len(path))
                for point in path:
                    cells.InsertCellPoint(points.InsertNextPoint(*map(float, point)))
        for (category, rapid, connected), (points, cells) in buffers.items():
            poly = vtkPolyData(); poly.SetPoints(points); poly.SetLines(cells)
            mapper = vtkPolyDataMapper(); mapper.SetInputData(poly)
            actor = vtkActor(); actor.SetMapper(mapper); actor.GetProperty().SetLineWidth(2)
            rgb = CONNECTED_COLOR if connected and self.show_connected.isChecked() else (145,145,145) if rapid else COLORS.get(category, (200,60,60))
            actor.GetProperty().SetColor(*(v/255 for v in rgb)); self.renderer.AddActor(actor)
            self.line_actors[(category, rapid, connected)] = actor
        for actor in self.body_actors: actor.SetVisibility(self.show_body.isChecked())
        for (category, rapid, connected), actor in self.line_actors.items():
            actor.SetVisibility((self.filter_category == '全部' or self.filter_category == category) and (not rapid or self.show_rapid.isChecked()))
        if reset and self.renderer.VisibleActorCount():
            if not self.has_camera:
                camera = self.renderer.GetActiveCamera()
                camera.SetFocalPoint(0,0,0); camera.SetPosition(1,-1,1); camera.SetViewUp(0,0,1)
                self.has_camera = True
            self.fit()
        else:
            self.viewer.GetRenderWindow().Render()
        self.setToolTip('\n'.join(problems[:10]))
        self.problemsChanged.emit(problems)
        return problems

    def fit(self):
        self.renderer.ResetCamera(); self.viewer.GetRenderWindow().Render()
