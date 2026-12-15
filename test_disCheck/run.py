"""Inspect saved intersections, their projections, and candidate workpiece edges."""
import io
import json
import math
import sqlite3
import sys
from pathlib import Path
from contextlib import closing

import cadquery as cq
import numpy as np
from PySide6 import QtCore, QtWidgets
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.GeomAbs import GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Line
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.gp import gp_Ax2, gp_Dir, gp_Pln, gp_Pnt
from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkCellPicker, vtkPolyDataMapper, vtkRenderer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'test_path_class'))
sys.path.insert(0, str(ROOT / 'test_GGCheck'))
from engine import _axis_basis, _rigid
from render import actor_for, line_actor_for
from fixed_registration import operation_display_matrix
from width_cache import WidthCache
import visual


def load_catalog(path):
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        info = json.loads(db.execute("SELECT value FROM metadata WHERE key='info'").fetchone()[0])
        rows = [(i, json.loads(data)) for i, data in db.execute(
            'SELECT id,data FROM results WHERE common IS NOT NULL ORDER BY id')]
    return info, rows


def load_geometry(path, index):
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        work = db.execute("SELECT value FROM metadata WHERE key='workpiece'").fetchone()
        common = db.execute('SELECT common FROM results WHERE id=?', (index,)).fetchone()
    if not work or not common or not common[0]:
        raise ValueError('快照中缺少工件或该重合体')
    return cq.Shape.importBrep(io.BytesIO(work[0])), cq.Shape.importBrep(io.BytesIO(common[0]))


def _sample_edge(edge, *, baseline=False):
    curve = BRepAdaptor_Curve(edge.wrapped)
    a, b = curve.FirstParameter(), curve.LastParameter()
    if not math.isfinite(a) or not math.isfinite(b) or b <= a:
        return None
    if baseline and curve.GetType() == GeomAbs_Line:
        return np.array([[p.X(), p.Y()] for p in (curve.Value(a), curve.Value(b))])
    length = edge.Length()
    count = max(2, min(1200, int(math.ceil(length / .005)) + 1))
    return np.array([[p.X(), p.Y()] for p in (curve.Value(t) for t in np.linspace(a, b, count))])


def _nearest(points, polyline):
    """Nearest points to finite sampled edge segments, evaluated in batches."""
    starts = polyline[:-1]
    vectors = polyline[1:] - starts
    norm = np.einsum('ij,ij->i', vectors, vectors)
    norm[norm < 1e-24] = 1.
    distances, nearest = [], []
    for offset in range(0, len(points), 256):
        pts = points[offset:offset+256]
        delta = pts[:, None, :] - starts[None, :, :]
        t = np.clip(np.einsum('ijk,jk->ij', delta, vectors) / norm, 0., 1.)
        closest = starts[None, :, :] + t[:, :, None] * vectors[None, :, :]
        squares = np.sum((pts[:, None, :] - closest) ** 2, axis=2)
        index = np.argmin(squares, axis=1)
        distances.extend(np.sqrt(squares[np.arange(len(pts)), index]))
        nearest.extend(closest[np.arange(len(pts)), index])
    return np.asarray(distances), np.asarray(nearest)


def _brep_projection_edges(shape):
    """Project BRep curves with OCCT HLR; these are curves, not a planar face."""
    algorithm = HLRBRep_Algo()
    algorithm.Add(shape.wrapped)
    algorithm.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0))))
    algorithm.Update()
    algorithm.Hide()
    result = HLRBRep_HLRToShape(algorithm)
    lines = []
    for name in ('VCompound', 'OutLineVCompound', 'Rg1LineVCompound', 'RgNLineVCompound'):
        projected = getattr(result, name)()
        if projected.IsNull():
            continue
        for edge in cq.Shape.cast(projected).Edges():
            points = _sample_edge(edge)
            if points is not None:
                lines.append(points)
    if not lines:
        raise ValueError('BRep 投影没有得到可见曲线')
    return lines


def inspect(row, fixed, workpiece, common, projection='mesh'):
    motion = next((m for m in row.get('path_motions', []) if not m.get('rapid')), None)
    if motion is None:
        raise ValueError('此结果没有可用的刀路记录')
    op = row['operation']
    rot, origin = visual.frame(op['msys'])
    transform = operation_display_matrix(fixed, str(fixed.get('target_layer', 36)), op)
    axis = transform[:3, :3] @ rot @ np.asarray(motion.get('axis', [0, 0, 1]), float)
    basis = _axis_basis(axis)
    shape = _rigid(common, basis.T)
    work = _rigid(workpiece, basis.T)
    rot = transform[:3, :3] @ rot
    origin = transform[:3, :3] @ origin + transform[:3, 3]
    path = visual.display_points(motion, rot, origin)
    if path is None:
        raise ValueError('无法显示刀路')
    path = (np.asarray(path) @ basis)[:, :2]
    # A thin curved solid can have large spurious projected triangles when
    # tessellation deflection is much larger than its characteristic thickness.
    area = abs(float(shape.Area()))
    thickness = 2. * abs(float(shape.Volume())) / area if area > 1e-20 else 0.
    deflection = max(1e-5, min(.001, thickness * .5))
    box = shape.BoundingBox()
    z = (box.zmin + box.zmax) / 2
    if projection == 'brep':
        projected_edges = _brep_projection_edges(shape)
        projected_points = np.concatenate(projected_edges)
        verts = np.column_stack((projected_points, np.zeros(len(projected_points))))
        triangles = np.empty((0, 3), dtype=int)
    else:
        projected_edges = []
        vertices, triangles = shape.tessellate(deflection)
        verts = np.asarray([[v.x, v.y, v.z] for v in vertices])
        if not len(triangles):
            raise ValueError('重合体无法生成显示投影')
    # A single cut through the entire overlap misses walls on shallow steps.
    # Use each disconnected solid's actual height range in tool coordinates.
    solids = [(solid, solid.BoundingBox()) for solid in shape.Solids()]
    candidates = []
    for face in work.Faces():
        surface = BRepAdaptor_Surface(face.wrapped)
        if surface.GetType() == GeomAbs_Plane:
            if abs(surface.Plane().Axis().Direction().Z()) > 1e-7:
                continue
            face_type = '平面'
        elif surface.GetType() == GeomAbs_Cylinder:
            if abs(surface.Cylinder().Axis().Direction().Z()) < 1 - 1e-7:
                continue
            face_type = '圆柱面'
        else:
            continue
        bb = face.BoundingBox()
        levels = set()
        for solid, bounds in solids:
            low, high = max(bb.zmin, bounds.zmin), min(bb.zmax, bounds.zmax)
            if high < low or (bb.xmax < bounds.xmin-1 or bb.xmin > bounds.xmax+1
                              or bb.ymax < bounds.ymin-1 or bb.ymin > bounds.ymax+1):
                continue
            # Keep the original nearby-wall heuristic for chamfers. For a wall
            # outside the central section require actual contact with the solid.
            if low <= z <= high:
                levels.add(z)
            elif solid.distance(face) <= 1e-6:
                levels.add((low + high) / 2)
        if levels and surface.GetType() == GeomAbs_Plane:
            # The orthogonal projection of one connected axial plane face
            # is a finite interval. A transverse bore splits a section but
            # leaves the wall above/below it. Never bridge distinct faces.
            normal = surface.Plane().Axis().Direction()
            tangent = np.array([-normal.Y(), normal.X()])
            tangent /= np.linalg.norm(tangent)
            origin_xy = np.asarray(surface.Plane().Location().Coord()[:2])
            coords = np.array([v.toTuple()[:2] for v in face.Vertices()])
            if len(coords) and all(e.geomType() == 'LINE' for e in face.Edges()):
                offsets = (coords - origin_xy) @ tangent
                lo, hi = offsets.min(), offsets.max()
            else:
                # Include extrema inside curved trim edges, not just vertices.
                angle = math.degrees(math.atan2(tangent[1], tangent[0]))
                aligned = face.rotate((0, 0, 0), (0, 0, 1), -angle).BoundingBox()
                offset = origin_xy @ tangent
                lo, hi = aligned.xmin - offset, aligned.xmax - offset
            points = origin_xy + np.outer([lo, hi], tangent)
            edge_distance = float(_nearest(verts[:, :2], points)[0].min())
            if edge_distance <= 1.:
                candidates.append((float(_nearest(path, points)[0].min()), edge_distance, face_type, points))
            continue
        for level in sorted(levels):
            plane = gp_Pln(gp_Pnt(0, 0, level), gp_Dir(0, 0, 1))
            section = BRepAlgoAPI_Section(face.wrapped, plane, False)
            section.Build()
            if not section.IsDone() or section.Shape().IsNull():
                continue
            for edge in cq.Shape.cast(section.Shape()).Edges():
                points = _sample_edge(edge, baseline=True)
                if points is None:
                    continue
                edge_distance = float(_nearest(verts[:, :2], points)[0].min())
                if edge_distance > 1.:
                    continue
                path_distance = float(_nearest(path, points)[0].min())
                candidates.append((path_distance, edge_distance, face_type, points))
    if not candidates:
        raise ValueError('此重合体附近未找到与刀轴平行的平面或圆柱面边界')
    candidates.sort(key=lambda x: (x[0], x[1]))
    # Sample projected triangle interiors as well as edges. This is only a
    # numerical preview: neither tessellation nor sampling certifies a maximum.
    if projection == 'brep':
        pts = verts[:, :2]
    else:
        n = 12
        weights = np.array([(i/n, j/n, 1-(i+j)/n) for i in range(n+1) for j in range(n+1-i)])
        triangles = np.asarray(triangles, dtype=int)
        pts = np.einsum('ij,tjk->tik', weights, verts[triangles, :2]).reshape(-1, 2)
    distances = np.full(len(pts), np.inf)
    closest = np.zeros_like(pts)
    owners = np.full(len(pts), -1, dtype=int)
    for edge_index, candidate in enumerate(candidates):
        current, near = _nearest(pts, candidate[3])
        better = current < distances
        distances[better] = current[better]
        closest[better] = near[better]
        owners[better] = edge_index
    index = int(np.argmax(distances))
    chosen = candidates[owners[index]]
    return {'shape': shape, 'vertices': verts, 'triangles': triangles,
            'path': path, 'edge': chosen[3], 'edges': [candidate[3] for candidate in candidates], 'face_type': chosen[2],
            'candidate_count': len(candidates), 'value': float(distances[index]),
            'point': pts[index], 'boundary_point': closest[index], 'z': z,
            'deflection': deflection, 'thickness_estimate': thickness,
            'projection': projection, 'projected_edges': projected_edges}


def projected_actor(data):
    pts = vtkPoints()
    for x, y, _ in data['vertices']:
        pts.InsertNextPoint(float(x), float(y), 0.)
    cells = vtkCellArray()
    for tri in data['triangles']:
        cells.InsertNextCell(3)
        for i in tri:
            cells.InsertCellPoint(int(i))
    poly = vtkPolyData(); poly.SetPoints(pts); poly.SetPolys(cells)
    mapper = vtkPolyDataMapper(); mapper.SetInputData(poly)
    actor = vtkActor(); actor.SetMapper(mapper); actor.GetProperty().SetColor(.92, .22, .17)
    actor.GetProperty().LightingOff()
    return actor


class PickInteractor(visual.SmoothInteractor):
    clicked = QtCore.Signal(float, float)

    def mousePressEvent(self, event):
        self._press = event.position() if event.button() == QtCore.Qt.MouseButton.LeftButton else None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        start = getattr(self, '_press', None)
        if start is not None and event.button() == QtCore.Qt.MouseButton.LeftButton:
            if (event.position() - start).manhattanLength() <= 3:
                self.clicked.emit(event.position().x(), event.position().y())
        self._press = None
        super().mouseReleaseEvent(event)


class AllIntersections(QtCore.QThread):
    ready = QtCore.Signal(object, object, object)
    progress = QtCore.Signal(int, int)

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            points, cells, cell_ids = vtkPoints(), vtkCellArray(), []
            with sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True) as db:
                total = db.execute('SELECT count(*) FROM results WHERE common IS NOT NULL').fetchone()[0]
                for number, (index, blob) in enumerate(db.execute(
                        'SELECT id,common FROM results WHERE common IS NOT NULL ORDER BY id'), 1):
                    if self.isInterruptionRequested():
                        self.ready.emit(None, None, None)
                        return
                    shape = cq.Shape.importBrep(io.BytesIO(blob))
                    vertices, triangles = shape.tessellate(.03)
                    offset = points.GetNumberOfPoints()
                    for point in vertices:
                        points.InsertNextPoint(point.x, point.y, point.z)
                    for triangle in triangles:
                        cells.InsertNextCell(3)
                        for vertex in triangle:
                            cells.InsertCellPoint(offset + vertex)
                        cell_ids.append(index)
                    if number % 20 == 0 or number == total:
                        self.progress.emit(number, total)
            poly = vtkPolyData(); poly.SetPoints(points); poly.SetPolys(cells)
            self.ready.emit(poly, cell_ids, None)
        except Exception as exc:
            self.ready.emit(None, None, str(exc))


class WidthCalculation(QtCore.QThread):
    batch = QtCore.Signal(str, object)
    progress = QtCore.Signal(str, int, int)
    failure = QtCore.Signal(str)

    def __init__(self, path, fixed, rows, mode, known):
        super().__init__()
        self.path, self.fixed, self.rows, self.mode = path, fixed, rows, mode
        self.known = set(known)

    def run(self):
        pending = {}
        try:
            with sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True) as db:
                entry = db.execute("SELECT value FROM metadata WHERE key='workpiece'").fetchone()
                if not entry:
                    raise ValueError('快照中没有工件 BRep')
                work = cq.Shape.importBrep(io.BytesIO(entry[0]))
                completed = len(self.known)
                for index, row in self.rows:
                    if index in self.known:
                        continue
                    if self.isInterruptionRequested():
                        break
                    try:
                        blob = db.execute('SELECT common FROM results WHERE id=?', (index,)).fetchone()
                        if not blob or not blob[0]:
                            raise ValueError('快照中没有重合体 BRep')
                        shape = cq.Shape.importBrep(io.BytesIO(blob[0]))
                        pending[index] = float(inspect(row, self.fixed, work, shape, self.mode)['value'])
                    except Exception:
                        pending[index] = None
                    completed += 1
                    if len(pending) >= 25:
                        self.batch.emit(self.mode, pending)
                        pending = {}
                    self.progress.emit(self.mode, completed, len(self.rows))
                if pending:
                    self.batch.emit(self.mode, pending)
        except Exception as exc:
            self.failure.emit(str(exc))


class Window(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('重合体投影与边界距离实验')
        self.resize(1400, 800)
        layout = QtWidgets.QVBoxLayout(self)
        source_row = QtWidgets.QHBoxLayout(); layout.addLayout(source_row)
        source_row.addWidget(QtWidgets.QLabel('检测数据'))
        self.datasets = QtWidgets.QComboBox(); source_row.addWidget(self.datasets, 1)
        self.datasets.setToolTip('选择 GGCheck 保存的不同模型检测快照；计算任务运行时需先等待完成或取消。')
        top = QtWidgets.QHBoxLayout(); layout.addLayout(top)
        top.addWidget(QtWidgets.QLabel('重合体'))
        self.cases = QtWidgets.QComboBox(); self.cases.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cases.setMinimumContentsLength(34); top.addWidget(self.cases, 1)
        top.addWidget(QtWidgets.QLabel('投影方式'))
        self.projection_mode = QtWidgets.QComboBox()
        self.projection_mode.addItem('网格区域采样', 'mesh')
        self.projection_mode.addItem('BRep 可见投影曲线', 'brep')
        top.addWidget(self.projection_mode)
        top.addWidget(QtWidgets.QLabel('宽度阈值 / mm'))
        self.threshold = QtWidgets.QDoubleSpinBox()
        self.threshold.setDecimals(9); self.threshold.setRange(0., 1e6)
        self.threshold.setSingleStep(.001); self.threshold.setValue(0.)
        self.threshold.setMaximumWidth(130)
        self.threshold.setToolTip('0 显示全部；大于 0 时显示估算宽度大于或等于阈值的记录，未计算和失败的记录暂不显示。')
        top.addWidget(self.threshold)
        self.show_all = QtWidgets.QCheckBox('左侧显示全部重合体'); top.addWidget(self.show_all)
        self.focus_max = QtWidgets.QCheckBox('右侧定位最大距离'); self.focus_max.setChecked(True); top.addWidget(self.focus_max)
        self.fit = QtWidgets.QPushButton('适合窗口'); top.addWidget(self.fit)
        self.all_status = QtWidgets.QLabel(); layout.addWidget(self.all_status)
        width_row = QtWidgets.QHBoxLayout(); layout.addLayout(width_row)
        self.width_status = QtWidgets.QLabel(); width_row.addWidget(self.width_status, 1)
        self.calculate_all = QtWidgets.QPushButton('计算全部宽度'); self.calculate_all.setEnabled(False)
        self.calculate_all.setToolTip('按当前投影方式计算全部重合体；已有缓存会直接复用，失败项可重新尝试。')
        width_row.addWidget(self.calculate_all)
        self.cancel_width = QtWidgets.QPushButton('取消计算'); self.cancel_width.setEnabled(False)
        width_row.addWidget(self.cancel_width)
        self.cache_status = QtWidgets.QLabel(); layout.addWidget(self.cache_status)
        self.info = QtWidgets.QLabel(); self.info.setWordWrap(True); layout.addWidget(self.info)
        self.split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal); layout.addWidget(self.split, 1)
        self.renderers, self.viewers = [], []
        for title in ('重合体 BRep', '刀轴投影 · 红色投影 / 绿色候选工件边界 / 蓝色刀路'):
            panel = QtWidgets.QWidget(); col = QtWidgets.QVBoxLayout(panel); col.setContentsMargins(0, 0, 0, 0)
            col.addWidget(QtWidgets.QLabel(title))
            renderer = vtkRenderer(); renderer.SetBackground(.92, .95, .98)
            viewer = PickInteractor(panel, renderer); viewer.GetRenderWindow().AddRenderer(renderer)
            viewer.GetRenderWindow().SetMultiSamples(0); viewer.Initialize(); col.addWidget(viewer, 1)
            self.renderers.append(renderer); self.viewers.append(viewer); self.split.addWidget(panel)
        self.split.setStretchFactor(0, 1); self.split.setStretchFactor(1, 1); self.split.setSizes([500, 500])
        self.picker = vtkCellPicker(); self.picker.SetTolerance(.005); self.picker.PickFromListOn()
        self.viewers[0].clicked.connect(self.pick_intersection)
        self.all_worker = None
        self.all_actor = None
        self.all_cell_ids = []
        self.all_poly = None
        self.all_original_ids = []
        self.all_visible_key = None
        self.width_worker = None
        self.manual_mode = None
        self.width_paused = False
        self.widths = {'mesh': {}, 'brep': {}}
        self.width_errors = {}
        self.visible_ids = set()
        self._closing = False
        self.threshold_timer = QtCore.QTimer(self); self.threshold_timer.setSingleShot(True)
        self.threshold_timer.setInterval(350); self.threshold_timer.timeout.connect(self.update_threshold)
        self.current_common = None
        self.current_data = None
        self.width_cache = None
        self._dataset_index = -1
        files = sorted((ROOT / 'test_GGCheck' / 'results').glob('*.sqlite'), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in files:
            try:
                with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
                    entry = db.execute("SELECT value FROM metadata WHERE key='info'").fetchone()
                meta = json.loads(entry[0]); source = meta['source']['identity']
                self.datasets.addItem('%s  ·  %d 项  ·  %s' % (Path(source).name, meta['count'], path.stem[:8]), str(path.resolve()))
                self.datasets.setItemData(self.datasets.count()-1, source, QtCore.Qt.ItemDataRole.ToolTipRole)
            except (OSError, sqlite3.Error, KeyError, ValueError, TypeError):
                continue
        if not self.datasets.count():
            self.info.setText('未找到可读取的 GGCheck 检测结果。'); return
        self.datasets.currentIndexChanged.connect(self.change_dataset)
        self.cases.currentIndexChanged.connect(self.refresh)
        self.projection_mode.currentIndexChanged.connect(self.change_projection)
        self.threshold.valueChanged.connect(lambda *_: self.threshold_timer.start())
        self.calculate_all.clicked.connect(self.calculate_all_widths)
        self.cancel_width.clicked.connect(self.cancel_width_calculation)
        self.fit.clicked.connect(self.fit_views)
        self.show_all.toggled.connect(self.toggle_all)
        self.focus_max.toggled.connect(self.apply_focus)
        self.change_dataset(0)

    def change_dataset(self, index):
        if index < 0 or self.width_worker is not None or self.all_worker is not None:
            return
        path = Path(self.datasets.itemData(index))
        try:
            before = path.stat()
            metadata, rows = load_catalog(path)
            if not isinstance(metadata.get('fixed_frame'), dict):
                raise ValueError('快照缺少可用的夹位配准信息')
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('快照读取期间发生变化，请重新选择')
        except Exception as exc:
            self.info.setText('读取检测数据失败：' + str(exc))
            if self._dataset_index >= 0:
                blocker = QtCore.QSignalBlocker(self.datasets)
                self.datasets.setCurrentIndex(self._dataset_index)
                del blocker
            return
        self.threshold_timer.stop()
        for widget in (self.cases, self.show_all, self.threshold):
            widget.blockSignals(True)
        self.cases.clear(); self.show_all.setChecked(False); self.threshold.setValue(0.)
        self.all_actor = None; self.all_poly = None; self.all_cell_ids = []; self.all_original_ids = []
        self.all_visible_key = None; self.current_common = None; self.current_data = None
        self.widths = {'mesh': {}, 'brep': {}}; self.width_errors = {}
        self.manual_mode = None; self.width_paused = False; self.width_cache = None
        self.picker.InitializePickList()
        for renderer, viewer in zip(self.renderers, self.viewers):
            renderer.RemoveAllViewProps(); viewer.GetRenderWindow().Render()
        self.all_status.clear()
        self.path = path
        self._dataset_index = index
        self.rows = rows
        self.snapshot_stamp = (before.st_size, before.st_mtime_ns)
        self.fixed = metadata['fixed_frame']
        try:
            self.width_cache = WidthCache(self.path, metadata)
            if self.width_cache.stamp != [before.st_size, before.st_mtime_ns]:
                raise ValueError('GGCheck 快照在读取期间变化，请重新打开距离实验')
            self.widths = self.width_cache.load()
            self.cache_status.setText('已恢复宽度缓存：网格 %d 项，BRep 曲线 %d 项。' %
                                      (len(self.widths['mesh']), len(self.widths['brep'])))
        except Exception as exc:
            self.width_cache = None
            self.cache_status.setText('宽度缓存不可用：' + str(exc))
        for i, row in self.rows:
            self.cases.addItem('%s  ·  原始行 %s  ·  体积 %.8g mm³' % (row.get('name', ''), row.get('lines', ''), row.get('volume') or 0), (i, row))
        self.case_indices = {index: pos for pos, (index, _) in enumerate(self.rows)}
        self.visible_ids = set(self.case_indices)
        preferred = next((j for j, (_, r) in enumerate(self.rows)
                          if '倒角0' in r.get('name', '') and r.get('lines') == '[19]'), 0)
        self.cases.setCurrentIndex(preferred if self.rows else -1)
        for widget in (self.cases, self.show_all, self.threshold):
            widget.blockSignals(False)
        self.calculate_all.setEnabled(bool(self.rows))
        self.cases.setEnabled(bool(self.rows)); self.show_all.setEnabled(bool(self.rows))
        if self.rows:
            self.refresh()
        else:
            self.info.setText('该模型的已保存检测结果中没有重合体。')
        self.width_status.setText('阈值为 0：显示全部 %d 个重合体。' % len(self.rows))

    def change_projection(self, *_):
        self.manual_mode = None
        self.width_paused = False
        self.update_threshold(refresh_current=True)

    def calculate_all_widths(self):
        if not self.snapshot_is_current():
            return
        mode = self.projection_mode.currentData()
        self.manual_mode = mode
        self.width_paused = False
        self.width_errors.pop(mode, None)
        self.widths[mode] = {index: value for index, value in self.widths[mode].items() if value is not None}
        if self.width_worker is not None and self.width_worker.isRunning():
            if self.width_worker.mode != mode:
                self.width_worker.requestInterruption()
                self.width_status.setText('正在切换投影方式，等待当前计算停止…')
            else:
                self.width_status.setText('继续计算当前投影方式的全部宽度…')
            self.cancel_width.setEnabled(True)
            return
        self.start_width_calculation()

    def cancel_width_calculation(self):
        self.manual_mode = None
        self.width_paused = True
        if self.width_worker is not None and self.width_worker.isRunning():
            self.width_worker.requestInterruption()
            self.cancel_width.setEnabled(False)
            self.width_status.setText('正在取消计算，已完成的结果会保存…')

    def snapshot_is_current(self):
        try:
            stat = self.path.stat()
            current = (stat.st_size, stat.st_mtime_ns) == self.snapshot_stamp
        except OSError:
            current = False
        if not current:
            if self.width_worker is not None:
                self.width_worker.requestInterruption()
            self.cache_status.setText('GGCheck 快照已变化，请重新打开距离实验以避免混用结果。')
        return current

    def update_threshold(self, refresh_current=False):
        if not self.snapshot_is_current():
            return
        if self.width_worker is not None and self.width_worker.isRunning():
            if ((self.threshold.value() == 0 and self.manual_mode is None)
                    or self.width_worker.mode != self.projection_mode.currentData()):
                self.width_worker.requestInterruption()
        self.apply_threshold(refresh_current=refresh_current)
        self.start_width_calculation()

    def start_width_calculation(self):
        if (self._closing or self.width_paused or self.width_worker is not None
                or not self.snapshot_is_current()):
            return
        mode = self.projection_mode.currentData()
        if self.threshold.value() == 0 and self.manual_mode != mode:
            return
        if mode in self.width_errors:
            return
        cache = self.widths[mode]
        if len(cache) >= len(self.rows):
            if self.manual_mode == mode:
                self.manual_mode = None
                self.width_status.setText('当前投影方式的全部 %d 项已有结果，无需重复计算。' % len(self.rows))
            return
        self.width_worker = WidthCalculation(self.path, self.fixed, self.rows, mode, cache)
        self.width_worker.batch.connect(self.receive_widths)
        self.width_worker.progress.connect(self.width_progress)
        self.width_worker.failure.connect(self.width_failed)
        self.width_worker.finished.connect(self.width_finished)
        self.cancel_width.setEnabled(True)
        self.datasets.setEnabled(False)
        self.width_status.setText('正在后台计算宽度 %d / %d…' % (len(cache), len(self.rows)))
        self.width_worker.start()

    def receive_widths(self, mode, values):
        if not self.snapshot_is_current():
            return
        self.widths[mode].update(values)
        self.save_widths(mode, values)
        if mode == self.projection_mode.currentData() and self.threshold.value() > 0:
            self.apply_threshold()

    def save_widths(self, mode, values):
        if self.width_cache is None:
            return
        try:
            if self.width_cache.save(mode, values):
                self.cache_status.setText('宽度缓存已保存：网格 %d 项，BRep 曲线 %d 项。' %
                                          (sum(v is not None for v in self.widths['mesh'].values()),
                                           sum(v is not None for v in self.widths['brep'].values())))
        except Exception as exc:
            self.width_cache = None
            self.cache_status.setText('宽度缓存保存失败：' + str(exc))

    def width_progress(self, mode, done, total):
        if mode == self.projection_mode.currentData():
            suffix = '；未计算项暂不显示' if self.threshold.value() > 0 else ''
            self.width_status.setText('正在后台计算宽度 %d / %d%s。' % (done, total, suffix))

    def width_failed(self, error):
        if self.width_worker is not None:
            self.width_errors[self.width_worker.mode] = error
        self.width_status.setText('批量计算宽度失败：' + error)

    def width_finished(self):
        worker = self.width_worker
        self.width_worker = None
        cancelled = worker is not None and worker.isInterruptionRequested()
        finished_mode = worker.mode if worker is not None else None
        if worker is not None:
            worker.deleteLater()
        self.cancel_width.setEnabled(False)
        if not self._closing:
            self.apply_threshold()
            if self.width_paused:
                self.width_status.setText('已取消；已完成的宽度已保留，可再次点击继续。')
            elif not cancelled and finished_mode == self.manual_mode:
                cache = self.widths[finished_mode]
                failed = sum(value is None for value in cache.values())
                self.manual_mode = None
                self.width_status.setText('计算完成：成功 %d 项，无法计算 %d 项。' % (len(cache)-failed, failed))
            self.start_width_calculation()
        if self.width_worker is None and self.all_worker is None:
            self.datasets.setEnabled(True)

    def apply_threshold(self, refresh_current=False):
        threshold = self.threshold.value()
        cache = self.widths[self.projection_mode.currentData()]
        self.visible_ids = (set(self.case_indices) if threshold == 0 else
                            {index for index, value in cache.items() if value is not None and value >= threshold})
        for pos, (index, _) in enumerate(self.rows):
            self.cases.view().setRowHidden(pos, index not in self.visible_ids)
        total = len(self.rows)
        failed = sum(value is None for value in cache.values())
        pending = total - len(cache)
        if threshold == 0:
            self.width_status.setText('阈值为 0：显示全部 %d 个重合体。' % total)
        else:
            self.width_status.setText('符合阈值 %d / %d；待计算 %d，无法计算 %d。' %
                                      (len(self.visible_ids), total, pending, failed))
            error = self.width_errors.get(self.projection_mode.currentData())
            if error:
                self.width_status.setText(self.width_status.text() + ' 批量计算失败：' + error)
        previous = self.cases.currentIndex()
        current = self.cases.currentData()
        changed = not current or current[0] not in self.visible_ids
        if changed:
            next_index = next((pos for pos, (index, _) in enumerate(self.rows) if index in self.visible_ids), -1)
            blocker = QtCore.QSignalBlocker(self.cases)
            self.cases.setCurrentIndex(next_index)
            del blocker
        self.update_all_actor()
        if changed or refresh_current:
            if self.cases.currentIndex() >= 0:
                self.refresh()
            else:
                self.current_common = None; self.current_data = None
                self.renderers[1].RemoveAllViewProps()
                self.info.setText('当前没有可显示的重合体；待计算项完成后会自动更新。')
                self.draw_left()
                self.viewers[1].GetRenderWindow().Render()
        elif previous >= 0 and self.show_all.isChecked():
            self.draw_left()

    def fit_views(self):
        for renderer, viewer in zip(self.renderers, self.viewers):
            renderer.ResetCamera(); renderer.ResetCameraClippingRange(); viewer.GetRenderWindow().Render()
        self.apply_focus()

    def apply_focus(self, *_):
        renderer, viewer = self.renderers[1], self.viewers[1]
        if self.focus_max.isChecked() and self.current_data is not None:
            data = self.current_data
            p, q = data['point'], data['boundary_point']
            center = (p + q) / 2.
            span = np.ptp(data['vertices'][:, :2], axis=0)
            camera = renderer.GetActiveCamera()
            camera.ParallelProjectionOn()
            camera.SetFocalPoint(float(center[0]), float(center[1]), 0.)
            camera.SetPosition(float(center[0]), float(center[1]), 1.)
            camera.SetViewUp(0, 1, 0)
            aspect = max(viewer.width(), 1) / max(viewer.height(), 1)
            camera.SetParallelScale(max(abs(p[1]-q[1]), abs(p[0]-q[0])/aspect,
                                        float(max(span)) * .04, 1e-5) * 1.5)
        else:
            renderer.ResetCamera()
        renderer.ResetCameraClippingRange(); viewer.GetRenderWindow().Render()

    def toggle_all(self, checked):
        if not self.snapshot_is_current():
            return
        if checked and self.all_poly is None and self.all_worker is None:
            self.all_status.setText('正在后台加载全部重合体，可继续观察当前结果…')
            self.all_worker = AllIntersections(self.path)
            self.all_worker.progress.connect(lambda n, total: self.all_status.setText('正在加载全部重合体 %d / %d' % (n, total)))
            self.all_worker.ready.connect(self.all_ready)
            self.all_worker.finished.connect(self.all_finished)
            self.datasets.setEnabled(False)
            self.all_worker.start()
        self.draw_left(reset_camera=True)

    def all_ready(self, poly, cell_ids, error):
        if error:
            self.all_status.setText('加载全部重合体失败：' + error)
            self.show_all.setChecked(False)
            return
        if poly is None:
            return
        self.all_poly = poly
        self.all_original_ids = cell_ids
        self.all_visible_key = None
        self.update_all_actor()
        self.all_status.setText('已加载全部重合体；左键点击可选择，拖动可旋转视图。')
        if self.show_all.isChecked():
            self.draw_left(reset_camera=True)

    def update_all_actor(self):
        if self.all_poly is None:
            return
        key = frozenset(self.visible_ids)
        if key == self.all_visible_key:
            return
        self.all_visible_key = key
        if len(key) == len(self.case_indices):
            poly = self.all_poly
            self.all_cell_ids = self.all_original_ids
        else:
            cells = vtkCellArray(); vertices = vtkIdList(); self.all_cell_ids = []
            for cell_index, index in enumerate(self.all_original_ids):
                if index not in key:
                    continue
                self.all_poly.GetCellPoints(cell_index, vertices)
                cells.InsertNextCell(vertices)
                self.all_cell_ids.append(index)
            poly = vtkPolyData(); poly.SetPoints(self.all_poly.GetPoints()); poly.SetPolys(cells)
        if not self.all_cell_ids:
            self.all_actor = None
            return
        mapper = vtkPolyDataMapper(); mapper.SetInputData(poly)
        self.all_actor = vtkActor(); self.all_actor.SetMapper(mapper)
        self.all_actor.GetProperty().SetColor(.85, .25, .22)

    def all_finished(self):
        worker = self.all_worker
        self.all_worker = None
        if worker is not None:
            worker.deleteLater()
        if self.width_worker is None and self.all_worker is None:
            self.datasets.setEnabled(True)

    def draw_left(self, reset_camera=False):
        renderer, viewer = self.renderers[0], self.viewers[0]
        renderer.RemoveAllViewProps(); self.picker.InitializePickList()
        if self.show_all.isChecked() and self.all_actor is not None:
            renderer.AddActor(self.all_actor); self.picker.AddPickList(self.all_actor)
        if self.current_common is not None:
            actor = actor_for(self.current_common, (.16, .46, .95), 1.)
            renderer.AddActor(actor)
            if not self.show_all.isChecked() or self.all_actor is None:
                self.picker.AddPickList(actor)
        if reset_camera and renderer.VisibleActorCount():
            renderer.ResetCamera()
        renderer.ResetCameraClippingRange(); viewer.GetRenderWindow().Render()

    def pick_intersection(self, x, y):
        if not self.show_all.isChecked() or self.all_actor is None:
            return
        viewer = self.viewers[0]
        width, height = viewer.GetRenderWindow().GetSize()
        px = x * width / max(viewer.width(), 1)
        py = height - y * height / max(viewer.height(), 1)
        if not self.picker.Pick(px, py, 0, self.renderers[0]):
            return
        cell = self.picker.GetCellId()
        if 0 <= cell < len(self.all_cell_ids):
            index = self.case_indices.get(self.all_cell_ids[cell])
            if index is not None:
                self.cases.setCurrentIndex(index)

    def refresh(self, *_):
        if not self.snapshot_is_current():
            return
        self.renderers[1].RemoveAllViewProps()
        self.current_data = None
        try:
            index, row = self.cases.currentData()
            work, common = load_geometry(self.path, index)
            self.current_common = common
            self.draw_left(reset_camera=not (self.show_all.isChecked() and self.all_actor is not None))
            data = inspect(row, self.fixed, work, common, self.projection_mode.currentData())
            self.current_data = data
            self.widths[data['projection']][index] = data['value']
            self.save_widths(data['projection'], {index: data['value']})
            # Inspect may have refined the shared BRep mesh. Refresh the left
            # actor as well so both views use the improved tessellation.
            self.draw_left(reset_camera=False)
            right = self.renderers[1]
            if data['projection'] == 'brep':
                for edge in data['projected_edges']:
                    right.AddActor(line_actor_for([(x, y, .01) for x, y in edge], (.92, .22, .17), 3.))
            else:
                right.AddActor(projected_actor(data))
            for edge in data['edges']:
                right.AddActor(line_actor_for([(x, y, .02) for x, y in edge], (.1, .65, .25), 3.))
            right.AddActor(line_actor_for([(x, y, .03) for x, y in data['path']], (.15, .36, .95), 2.))
            p, q = data['point'], data['boundary_point']
            right.AddActor(line_actor_for([(p[0], p[1], .04), (q[0], q[1], .04)], (1., .65, 0.), 3.))
            camera = right.GetActiveCamera(); camera.ParallelProjectionOn()
            camera.SetPosition(0, 0, 1); camera.SetFocalPoint(0, 0, 0); camera.SetViewUp(0, 1, 0)
            if data['projection'] == 'brep':
                detail = 'BRep 可见投影曲线采样；未构造完整投影面，未检查区域内部'
            else:
                warning = '；极薄实体精度不足' if data['thickness_estimate'] < data['deflection'] else ''
                detail = '投影网格偏差设置 %.2g mm%s' % (data['deflection'], warning)
            self.info.setText('估算宽度 %.7g mm · %s候选边界（%d 条） · %s。黄色：估算距离；候选边界和采样结果尚未保证准确。' % (data['value'], data['face_type'], data['candidate_count'], detail))
            self.apply_focus()
            if not self.focus_max.isChecked():
                right.ResetCamera(); right.ResetCameraClippingRange(); self.viewers[1].GetRenderWindow().Render()
        except Exception as exc:
            self.info.setText('无法识别候选边界：' + str(exc))
            for viewer in self.viewers:
                viewer.GetRenderWindow().Render()

    def closeEvent(self, event):
        running = [worker for worker in (self.all_worker, self.width_worker)
                   if worker is not None and worker.isRunning()]
        if running:
            if not self._closing:
                self._closing = True
                for worker in running:
                    worker.requestInterruption()
                    worker.finished.connect(self.close)
            self.all_status.setText('正在停止后台加载…')
            event.ignore()
            return
        for viewer in self.viewers:
            viewer.GetRenderWindow().Finalize()
        super().closeEvent(event)


if __name__ == '__main__':
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = Window(); window.show(); sys.exit(app.exec())
