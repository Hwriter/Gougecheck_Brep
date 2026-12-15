"""Toolpath classifier UI plus PRT-native BRep interference prototype."""
import importlib.util
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from contextlib import closing

import cadquery as cq
import numpy as np
from PySide6 import QtCore, QtWidgets

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT/'test_disCheck') not in sys.path:
    sys.path.insert(0, str(ROOT/'test_disCheck'))

from engine import LINE, cutter_tool, merge_lines, SweepCache, hole_envelope, hole_envelope_legacy, transformed, common, _rigid
from projection_envelope import projected_common
from tool_info import describe_tool
from detection_history import append_detection_record
from render import actor_for, line_actor_for, common_actor_for
from result_store import save_results, load_results, model_info
from test_disCheck.run import inspect as inspect_projection
from width_cache import WidthCache, ALGORITHM_VERSION
from test_path_class.classify import classify_export as original_classify, read_text
from test_path_class.fixed_registration import operation_display_matrix
from vtkmodules.vtkRenderingCore import vtkCamera, vtkCellPicker
import visual

WIDTH_METHOD = 'brep-visible-curves-v%d' % ALGORITHM_VERSION


def projection_fit_frame(data, aspect):
    """Fit the complete projected intersection, independent of long candidate edges."""
    points = []
    for edge in data.get('projected_edges') or []:
        array = np.asarray(edge, dtype=float)
        if array.ndim == 2 and array.shape[1] >= 2 and len(array):
            points.append(array[:, :2])
    if not points:
        vertices = np.asarray(data.get('vertices', []), dtype=float)
        if vertices.ndim == 2 and vertices.shape[1] >= 2 and len(vertices):
            points.append(vertices[:, :2])
    for key in ('point', 'boundary_point'):
        value = np.asarray(data.get(key, []), dtype=float)
        if value.ndim == 1 and len(value) >= 2:
            points.append(value[None, :2])
    if not points:
        raise ValueError('No projected geometry to fit')
    points = np.concatenate(points)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError('No finite projected geometry to fit')
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2.
    span = high - low
    scale = max(float(span[1]) / 2., float(span[0]) / (2. * max(float(aspect), 1e-9)), 1e-5) * 1.1
    return center, scale


def has_sweep(row):
    return bool(row.get('sweep_available', row.get('sweep') is not None))


def rebuild_sweep(row, fixed_frame, operation):
    motions = row.get('path_motions') or []
    if not motions:
        raise ValueError('结果中缺少扫掠所需的刀路')
    tool = cutter_tool(operation)
    if row.get('kind') == '铣孔整体投影':
        shape = (hole_envelope(motions, tool) if row.get('sweep_algorithm') == 'projected_path_v1'
                 else hole_envelope_legacy(motions, tool))
    else:
        if len(motions) != 1:
            raise ValueError('结果中的刀路无法唯一重建扫掠体')
        shape = SweepCache(max_entries=0).sweep(motions[0], tool)
    shape = transformed(shape, operation.get('msys'))
    target = str(fixed_frame.get('target_layer', 36))
    matrix = operation_display_matrix(fixed_frame, target, operation)
    return _rigid(shape, matrix[:3, :3], matrix[:3, 3])


class SweepRebuilder(QtCore.QThread):
    ready = QtCore.Signal(object)

    def __init__(self, index, generation, row, fixed_frame, operation):
        super().__init__()
        self.index, self.generation = index, generation
        self.row, self.fixed_frame, self.operation = row, fixed_frame, operation

    def run(self):
        try:
            if self.isInterruptionRequested():
                return
            shape = rebuild_sweep(self.row, self.fixed_frame, self.operation)
            if not self.isInterruptionRequested():
                self.ready.emit((self.index, self.generation, shape, None))
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.ready.emit((self.index, self.generation, None, str(exc)))

def keep_projection_in_clip_range(renderer):
    """Keep the orthographic projection plane in front of VTK's near plane.

    VTK expands the clipping range with parallel scale. A fixed camera one
    unit from the projection plane is eventually clipped while zooming out.
    Moving along the viewing direction does not change an orthographic image.
    """
    camera = renderer.GetActiveCamera()
    focal = np.asarray(camera.GetFocalPoint(), dtype=float)
    position = np.asarray(camera.GetPosition(), dtype=float)
    direction = position - focal
    distance = float(np.linalg.norm(direction))
    if distance < 1e-12:
        direction = np.array([0., 0., 1.])
    else:
        direction /= distance
    distance = max(1., 2. * camera.GetParallelScale() + 1.)
    camera.SetPosition(*(focal + direction * distance))
    renderer.ResetCameraClippingRange()


class LinkedInteractor(visual.SmoothInteractor):
    cameraChanged = QtCore.Signal()
    pointClicked = QtCore.Signal(float, float)

    def mousePressEvent(self, event):
        self._click_start = event.position() if event.button() == QtCore.Qt.MouseButton.LeftButton else None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        start = getattr(self, '_click_start', None)
        if start is not None and event.button() == QtCore.Qt.MouseButton.LeftButton:
            if (event.position()-start).manhattanLength() <= 3:
                self.pointClicked.emit(event.position().x(), event.position().y())
        self._click_start = None
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event):
        moving = self.last is not None and bool(self.renderer.VisibleActorCount())
        super().mouseMoveEvent(event)
        if moving:
            self.cameraChanged.emit()

    def wheelEvent(self, event):
        if not self.renderer.VisibleActorCount():
            event.accept()
            return
        camera = self.renderer.GetActiveCamera()
        factor = 1.15 ** (event.angleDelta().y() / 120.)
        width, height = self.GetRenderWindow().GetSize()
        x = event.position().x() * width / max(self.width(), 1)
        y = height - event.position().y() * height / max(self.height(), 1)
        self.renderer.SetWorldPoint(*camera.GetFocalPoint(), 1.)
        self.renderer.WorldToDisplay()
        depth = self.renderer.GetDisplayPoint()[2]

        def world_at_cursor():
            self.renderer.SetDisplayPoint(x, y, depth)
            self.renderer.DisplayToWorld()
            world = np.asarray(self.renderer.GetWorldPoint(), dtype=float)
            return world[:3] / world[3] if abs(world[3]) > 1e-12 else None

        before = world_at_cursor()
        if camera.GetParallelProjection():
            camera.SetParallelScale(camera.GetParallelScale() / factor)
        else:
            camera.Dolly(factor)
        after = world_at_cursor()
        if before is not None and after is not None:
            delta = before - after
            camera.SetPosition(*(np.asarray(camera.GetPosition()) + delta))
            camera.SetFocalPoint(*(np.asarray(camera.GetFocalPoint()) + delta))
        if getattr(self, 'projection_2d', False):
            keep_projection_in_clip_range(self.renderer)
        else:
            self.renderer.ResetCameraClippingRange()
        self.GetRenderWindow().Render()
        self.cameraChanged.emit()
        event.accept()


visual.SmoothInteractor = LinkedInteractor


def registered_reference_instances(fixed_frame):
    if not fixed_frame:
        return []
    instances = fixed_frame.get('target_instances') or [
        {'body_id': body_id, 'matrix': np.eye(4).tolist()}
        for body_id in fixed_frame.get('target_body_ids', [])
    ]
    return [
        {'body_id': str(item['body_id']),
         'matrix': np.asarray(item.get('matrix', np.eye(4)), dtype=float)}
        for item in instances
    ]

spec = importlib.util.spec_from_file_location('path_class_window', ROOT/'test_path_class'/'run.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def classify_with_tools(folder):
    data = original_classify(folder)
    manifest = json.loads(read_text(Path(folder)/'manifest.json'))
    original = {op['identifier']: op for op in manifest.get('operations', [])}
    for op in data['operations']:
        metadata = original.get(op['identifier'], {})
        for key in ('tool_dimensions', 'tool_name', 'tool_journal_id'):
            op[key] = metadata.get(key, {} if key == 'tool_dimensions' else None)
    return data


base.classify_export = classify_with_tools
_original_display_points = visual.display_points


class BRepPathView(base.PathView):
    """Keep path-class controls, but draw its workpiece actors from cached PRT BReps."""
    def __init__(self):
        self.brep_bodies = {}
        self._motion_meta = {}
        self._hover_cells = {}
        self._hover_actor_cells = {}
        self._highlight_actor = None
        self._active_hover = None
        self._picker = None
        self._brep_actor_cache = {}
        super().__init__()
        self.show_paths = QtWidgets.QCheckBox('显示刀路')
        self.show_paths.setChecked(True)
        controls = self.layout().itemAt(0).layout()
        controls.insertWidget(controls.indexOf(self.show_body) + 1, self.show_paths)
        self.show_paths.toggled.connect(self.update_visibility)
        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.015)
        self._picker.PickFromListOn()
        interactor = self.viewer.GetRenderWindow().GetInteractor()
        interactor.AddObserver('MouseMoveEvent', self._on_mouse_move, 1.0)
        interactor.AddObserver('LeaveEvent', self._on_mouse_leave, 1.0)

    def set_selection(self, ops, bodies, fixed_frame=None):
        self._motion_meta = {}
        for operation in ops:
            motions = operation.get('motions', [])
            connected = visual.connected_line_motion_indices(motions)
            for index, motion in enumerate(motions):
                key = (base.category_for(motion.get('kind', '')), bool(motion.get('rapid')), index in connected)
                self._motion_meta[id(motion)] = {
                    'operation': operation, 'original': motion, 'merged': None, 'key': key,
                }
            for merged in merge_lines(motions):
                for index in merged.get('source_motion_indices', []):
                    if not 0 <= index < len(motions):
                        continue
                    original = motions[index]
                    supported = original.get('kind') in LINE or original.get('kind') in ('圆弧', '整圆')
                    if not original.get('rapid') and supported:
                        self._motion_meta[id(original)]['merged'] = merged
        return super().set_selection(ops, bodies, fixed_frame)

    def set_brep_bodies(self, bodies):
        self.brep_bodies = {str(key): value for key, value in (bodies or {}).items()}
        self._brep_actor_cache = {}
        self._lock_registered_view()
        self.redraw(reset=False)

    def redraw(self, *args, **kwargs):
        self._hover_cells = {}
        self._clear_hover(render=False)
        original = visual.display_points

        def tracked_display_points(motion, rotation, origin):
            path = original(motion, rotation, origin)
            meta = self._motion_meta.get(id(motion))
            if meta is not None and path is not None and len(path) >= 2:
                self._hover_cells.setdefault(meta['key'], []).append(meta)
            return path

        visual.display_points = tracked_display_points
        try:
            result = super().redraw(*args, **kwargs)
        finally:
            visual.display_points = original
        if self.brep_bodies:
            self._replace_mesh_bodies()
        self.update_visibility()
        return result

    def _display_models(self):
        if self.brep_bodies:
            if self.fixed_frame:
                basis = self.frame_mode.currentData()
                if basis == 'native':
                    basis = str(self.fixed_frame.get('target_layer', 36))
                matrix = self.fixed_frame.get('display_bases', {}).get(str(basis))
                if matrix is None:
                    matrix = np.eye(4).tolist()
                return [(item['body_id'], np.asarray(matrix, dtype=float) @ item['matrix'])
                        for item in registered_reference_instances(self.fixed_frame)]
            return [(key, np.eye(4)) for key in self.brep_bodies]
        basis = self.frame_mode.currentData()
        use_fixed = bool(self.fixed_frame and basis != 'native')
        if use_fixed:
            base_matrix = np.asarray(self.fixed_frame['display_bases'][str(basis)])
            instances = self.fixed_frame.get('target_instances') or [
                {'body_id': key, 'matrix': np.eye(4).tolist()}
                for key in self.fixed_frame.get('target_body_ids', [])
            ]
            return [(str(item['body_id']), base_matrix @ np.asarray(item['matrix'], dtype=float))
                    for item in instances]
        keys = {str(body_id) for operation in self.ops for body_id in operation.get('body_ids', [])}
        return [(key, np.eye(4)) for key in keys]

    def _lock_registered_view(self):
        if not self.brep_bodies or not self.fixed_frame:
            return
        native = self.frame_mode.findData('native')
        if native < 0:
            return
        if self.frame_mode.currentData() == 'native':
            default = self.frame_mode.findData(str(self.fixed_frame.get('default_basis', 36)))
            if default >= 0:
                self.frame_mode.setCurrentIndex(default)
        self.frame_mode.removeItem(native)

    def _replace_mesh_bodies(self):
        for actor in self.body_actors:
            self.renderer.RemoveActor(actor)
        self.body_actors = []
        for key, matrix in self._display_models():
            shape = self.brep_bodies.get(key)
            if shape is None:
                continue
            cache_key = (key, matrix.tobytes())
            actor = self._brep_actor_cache.get(cache_key)
            if actor is None:
                placed = _rigid(shape, matrix[:3, :3], matrix[:3, 3])
                actor = actor_for(placed, (.68, .72, .77), .38)
                self._brep_actor_cache[cache_key] = actor
            self.body_actors.append(actor)
            self.renderer.AddActor(actor)
        for actor in self.body_actors:
            actor.SetVisibility(self.show_body.isChecked())
        self.renderer.ResetCameraClippingRange()
        self.viewer.GetRenderWindow().Render()

    def update_visibility(self, *args):
        super().update_visibility(*args)
        if hasattr(self, 'show_paths') and not self.show_paths.isChecked():
            for actor in self.line_actors.values():
                actor.SetVisibility(False)
            self._clear_hover(render=False)
        if self._picker is not None:
            self._refresh_picker()
        self.viewer.GetRenderWindow().Render()

    @staticmethod
    def _actor_key(actor):
        return actor.GetAddressAsString('') if actor is not None else ''

    def _refresh_picker(self):
        if self._picker is None:
            return
        self._picker.InitializePickList()
        self._hover_actor_cells = {}
        for key, actor in self.line_actors.items():
            self._hover_actor_cells[self._actor_key(actor)] = self._hover_cells.get(key, [])
            if actor.GetVisibility():
                self._picker.AddPickList(actor)

    def _on_mouse_move(self, interactor, _event):
        if self._picker is None:
            return
        x, y = interactor.GetEventPosition()
        if not self._picker.Pick(x, y, 0.0, self.renderer):
            self._clear_hover()
            return
        actor = self._picker.GetActor()
        cell_id = self._picker.GetCellId()
        cells = self._hover_actor_cells.get(self._actor_key(actor), [])
        if cell_id < 0 or cell_id >= len(cells):
            self._clear_hover()
            return
        meta = cells[cell_id]
        merged = meta.get('merged')
        if merged is None:
            self._clear_hover()
            return
        identity = (id(meta['operation']), tuple(merged.get('source_motion_indices', [])))
        if identity == self._active_hover:
            return
        operation = meta['operation']
        try:
            rotation, origin = visual.frame(operation.get('msys'))
            basis = self.frame_mode.currentData()
            if self.fixed_frame and basis != 'native':
                matrix = operation_display_matrix(self.fixed_frame, basis, operation)
                rotation = matrix[:3, :3] @ rotation
                origin = matrix[:3, :3] @ origin + matrix[:3, 3]
            path = _original_display_points(merged, rotation, origin)
            if path is None or len(path) < 2:
                self._clear_hover()
                return
        except Exception:
            self._clear_hover()
            return
        self._clear_hover(render=False)
        self._highlight_actor = line_actor_for(path)
        self.renderer.AddActor(self._highlight_actor)
        self._active_hover = identity
        self.viewer.GetRenderWindow().Render()

    def _clear_hover(self, render=True):
        if self._highlight_actor is None:
            self._active_hover = None
            return
        self.renderer.RemoveActor(self._highlight_actor)
        self._highlight_actor = None
        self._active_hover = None
        if render and self.viewer is not None:
            self.viewer.GetRenderWindow().Render()

    def _on_mouse_leave(self, _interactor, _event):
        self._clear_hover()


base.PathView = BRepPathView


def match_imported_body(body_id, target_bounds, solid_bounds, display_bodies):
    scored = sorted(((float(np.max(np.abs(bounds-target_bounds))), solid)
                     for solid, bounds in solid_bounds), key=lambda item: item[0])
    if not scored:
        raise RuntimeError('STEP BRep 中没有可匹配的实体：' + body_id)
    if scored[0][0] > 0.05:
        # NX's analytic bounding box can be conservative by tenths of a mm.
        # The exported display mesh provides an independent, tighter bound;
        # never use it to choose between multiple plausible STEP solids.
        mesh = display_bodies.get(body_id)
        points = np.asarray(mesh.points, dtype=float) if mesh is not None else np.empty((0, 3))
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not np.isfinite(points).all():
            raise RuntimeError('PRT 实体 %s 的边界无法与 STEP 匹配，且缺少可验证的显示网格' % body_id)
        mesh_bounds = np.r_[points.min(axis=0), points.max(axis=0)]
        candidates = [(float(np.max(np.abs(bounds-mesh_bounds))), solid)
                      for solid, bounds in solid_bounds if np.max(np.abs(bounds-mesh_bounds)) <= 0.05]
        if len(candidates) != 1:
            raise RuntimeError('PRT 实体 %s 的显示网格边界对应 %d 个 STEP 候选实体，无法可靠区分' %
                               (body_id, len(candidates)))
        shape = candidates[0][1]
        mesh_volume = abs(float(mesh.volume))
        solid_volume = abs(float(shape.Volume()))
        if mesh_volume <= 0 or abs(mesh_volume-solid_volume) > max(mesh_volume*.01, 1e-6):
            raise RuntimeError('PRT 实体 %s 的显示网格与唯一 STEP 候选体积差异过大' % body_id)
        return shape
    best_error = scored[0][0]
    tied = [solid for error, solid in scored if error <= best_error+1e-9]
    if len(tied) > 1:
        if body_id not in display_bodies:
            raise RuntimeError('PRT 实体 %s 有多个边界相同的 STEP 候选实体，无法可靠区分' % body_id)
        mesh_volume = abs(float(display_bodies[body_id].volume))
        ranked = sorted(((abs(abs(float(solid.Volume()))-mesh_volume), solid) for solid in tied),
                        key=lambda item: item[0])
        if len(ranked) > 1 and abs(ranked[1][0]-ranked[0][0]) <= max(1e-8, mesh_volume*1e-9):
            raise RuntimeError('PRT 实体 %s 有多个几何近似的 STEP 候选实体，无法可靠区分' % body_id)
        tied = [ranked[0][1]]
    return tied[0]


def read_step_layer_solids(step_path):
    """Read the STEP translator's native layer assignments with XCAF."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDF import TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_LayerTool, XCAFDoc_ShapeTool

    reader = STEPCAFControl_Reader()
    reader.SetLayerMode(True)
    if reader.ReadFile(str(step_path)) != IFSelect_RetDone:
        raise ValueError('STEP 图层读取失败')
    document = TDocStd_Document(TCollection_ExtendedString('step_layers'))
    if not reader.Transfer(document):
        raise ValueError('STEP 图层转换失败')
    tool = XCAFDoc_DocumentTool.LayerTool_s(document.Main())
    labels = TDF_LabelSequence(); tool.GetLayerLabels(labels)
    result = {}
    for index in range(1, labels.Length()+1):
        label = labels.Value(index)
        name = TCollection_ExtendedString()
        if not tool.GetLayer(label, name):
            continue
        shapes = TDF_LabelSequence(); XCAFDoc_LayerTool.GetShapesOfLayer_s(label, shapes)
        solids = []
        for item in range(1, shapes.Length()+1):
            raw = XCAFDoc_ShapeTool.GetShape_s(shapes.Value(item))
            if raw.IsNull():
                continue
            for solid in cq.Shape.cast(raw).Solids():
                if not any(solid.wrapped.IsSame(existing.wrapped) for existing, _ in solids):
                    box = solid.BoundingBox()
                    solids.append((solid, np.array([box.xmin, box.ymin, box.zmin,
                                                    box.xmax, box.ymax, box.zmax], dtype=float)))
        if solids:
            result[str(name.ToExtString())] = solids
    return result


def export_prt_breps(source_prt, journal_exe, body_metadata, display_bodies, fixed_frame, progress):
    """Load one registered reference workpiece, not one body copy per fixture setup."""
    if not fixed_frame:
        raise ValueError('没有可用的固定夹位配准，无法选择统一工件 BRep')
    body_ids = list(dict.fromkeys(
        item['body_id'] for item in registered_reference_instances(fixed_frame)
    ))
    if not body_ids:
        raise ValueError('配准结果没有目标夹位实体，无法确定统一工件 BRep')

    nx_root = Path(journal_exe).resolve().parent.parent
    translator_dir = nx_root/'STEP214UG'
    translator = translator_dir/'step214ug.exe'
    translator_bin = translator_dir/'step214ug.bin'
    settings_path = translator_dir/'ugstep214.def'
    if not translator.is_file() or not translator_bin.is_file() or not settings_path.is_file():
        raise FileNotFoundError('NX STEP214 翻译器、Bin 文件或配置文件不存在：'+str(translator_dir))

    expected = {}
    for body_id in body_ids:
        info = body_metadata.get(body_id) or body_metadata.get(str(body_id))
        bounds = np.asarray((info or {}).get('bounds', []), dtype=float)
        if bounds.shape != (6,) or not np.isfinite(bounds).all():
            raise ValueError('PRT 分类数据缺少实体边界：'+body_id)
        expected[body_id] = bounds

    with tempfile.TemporaryDirectory(prefix='prt_brep_') as temp_dir:
        temp = Path(temp_dir)
        step_path = temp/'source_bodies.stp'
        log_path = temp/'step214.log'
        translator_dir_env = str(translator_dir)+os.sep
        env = os.environ.copy()
        env.update({
            'UGII_BASE_DIR': str(nx_root),
            # NX10 appends step214ug.bin directly to this value.
            'STEP214UG_DIR': translator_dir_env,
            'ROSE_DB': translator_dir_env,
            'ROSE': translator_dir_env,
        })
        env['PATH'] = os.pathsep.join((str(nx_root/'UGII'), str(translator_dir), env.get('PATH', '')))
        progress.emit('正在从 PRT 导出实体 BRep')
        command = [
            str(translator), str(source_prt), 'o='+str(step_path),
            'l='+str(log_path), 'd='+str(settings_path),
        ]
        proc = subprocess.run(
            command, cwd=str(translator_dir), env=env, capture_output=True, timeout=600,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
        )
        output_log = (proc.stdout+b'\n'+proc.stderr).decode('mbcs', errors='replace')
        translator_log = log_path.read_text(encoding='mbcs', errors='replace') if log_path.is_file() else ''
        if not step_path.is_file() or step_path.stat().st_size < 128:
            detail = '\n'.join(x for x in (output_log[-4000:], translator_log[-8000:]) if x)
            raise RuntimeError(
                'NX STEP214 翻译器未生成 PRT BRep 文件；exit=%s\n%s' %
                (proc.returncode, detail or '翻译器没有提供日志')
            )

        progress.emit('正在读取 PRT BRep 并匹配配准参考工件')
        imported = cq.importers.importStep(str(step_path)).val()
        solids = imported.Solids()
        if not solids:
            raise RuntimeError('STEP214 文件中没有可用的实体 BRep')
        solid_bounds = []
        for solid in solids:
            box = solid.BoundingBox()
            solid_bounds.append((solid, np.array(
                [box.xmin, box.ymin, box.zmin, box.xmax, box.ymax, box.zmax], dtype=float
            )))

        need_layers = False
        for target_bounds in expected.values():
            errors = sorted(float(np.max(np.abs(bounds-target_bounds))) for _, bounds in solid_bounds)
            if errors and (errors[0] > .05 or len(errors) > 1 and errors[1] <= errors[0] + 1e-9):
                need_layers = True
                break
        layer_solids = {}
        if need_layers:
            progress.emit('正在读取 STEP 实体图层以区分夹位')
            try:
                layer_solids = read_step_layer_solids(step_path)
            except Exception:
                layer_solids = {}

        shapes = {}
        for body_id, target_bounds in expected.items():
            layer = (body_metadata.get(body_id) or {}).get('layer')
            if layer_solids and layer is not None and str(layer) not in layer_solids:
                raise RuntimeError('STEP 中没有 PRT 实体 %s 所属图层 %s 的实体' % (body_id, layer))
            candidates = layer_solids.get(str(layer), solid_bounds)
            shape = match_imported_body(body_id, target_bounds, candidates, display_bodies)
            if not shape.isValid():
                raise RuntimeError('PRT 实体 BRep 无效：'+body_id)
            shapes[body_id] = shape
        return shapes


class BrepLoader(QtCore.QThread):
    loaded = QtCore.Signal(object)
    progress = QtCore.Signal(str)

    def __init__(self, source_prt, journal_exe, body_metadata, display_bodies, fixed_frame):
        super().__init__()
        self.source_prt = source_prt
        self.journal_exe = journal_exe
        self.body_metadata = body_metadata
        self.display_bodies = display_bodies
        self.fixed_frame = fixed_frame

    def run(self):
        try:
            shapes = export_prt_breps(
                self.source_prt, self.journal_exe, self.body_metadata,
                self.display_bodies, self.fixed_frame, self.progress,
            )
            self.loaded.emit((shapes, None))
        except Exception:
            self.loaded.emit((None, traceback.format_exc()))


def analyze_width(row, fixed_frame):
    from engine import _axis_basis
    operation = row.get('operation') or {}
    active = [m for m in (row.get('path_motions') or []) if not m.get('rapid')]
    if not active:
        raise ValueError('没有有效的切削路径')
    axes = [np.asarray(m.get('axis', [0, 0, 1]), dtype=float) for m in active]
    if any(np.linalg.norm(axis-axes[0]) > 1e-7 for axis in axes):
        raise ValueError('刀轴在该工序内变化')
    rotation, _ = visual.frame(operation.get('msys'))
    target = str(fixed_frame.get('target_layer', 36))
    matrix = operation_display_matrix(fixed_frame, target, operation)
    basis = _axis_basis(matrix[:3, :3] @ rotation @ axes[0])
    data = inspect_projection(row, fixed_frame, row['workpiece'], row['common'], 'brep')
    point = basis @ np.array([*data['point'], data['z']])
    boundary = basis @ np.array([*data['boundary_point'], data['z']])
    depth = {'value': data['value'], 'point': point.tolist(),
             'boundary_point': boundary.tolist(), 'method': WIDTH_METHOD}
    return depth, data


def calculate_width(row, operation, motions, fixed_frame, calculator=None):
    row['depth'] = None
    row['depth_error'] = None
    row['depth_version'] = WIDTH_METHOD
    if row.get('common') is None:
        return
    try:
        row['depth'], _ = analyze_width(row, fixed_frame)
    except Exception as exc:
        row['depth_error'] = str(exc)


def open_width_cache(source):
    _, path = model_info(source)
    before = path.stat()
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        entry = db.execute("SELECT value FROM metadata WHERE key='info'").fetchone()
    if not entry:
        raise ValueError('结果快照缺少元数据')
    cache = WidthCache(path, json.loads(entry[0]))
    if cache.stamp != [before.st_size, before.st_mtime_ns]:
        raise ValueError('读取宽度缓存期间快照发生变化')
    return cache


class ResultLoader(QtCore.QThread):
    loaded = QtCore.Signal(object)
    progress = QtCore.Signal(str)

    def __init__(self, source, fixed_frame):
        super().__init__()
        self.source = source
        self.fixed_frame = fixed_frame
        self.load_message = ''
        self.width_cache = None

    def run(self):
        try:
            rows = load_results(self.source, self.fixed_frame,
                lambda n, total: self.progress.emit('正在恢复结果 %d / %d' % (n, total)))
            if rows is not None:
                for row in rows:
                    if row.get('depth_version') != WIDTH_METHOD:
                        row['depth'] = None
                        row['depth_error'] = None
                try:
                    self.width_cache = open_width_cache(self.source)
                    values = self.width_cache.load()['brep']
                    details = self.width_cache.load_details('brep')
                    restored = 0
                    for row in rows:
                        index = row.get('_result_id')
                        if row.get('common') is None or index not in values:
                            continue
                        try:
                            motions = [m for m in (row.get('path_motions') or []) if not m.get('rapid')]
                            axes = [np.asarray(m.get('axis', [0, 0, 1]), float) for m in motions]
                            consistent = bool(axes) and all(a.shape == (3,) and np.isfinite(a).all() for a in axes)
                            consistent = consistent and all(np.linalg.norm(a-axes[0]) <= 1e-7 for a in axes)
                        except (AttributeError, TypeError, ValueError):
                            consistent = False
                        if consistent:
                            row['depth'] = details.get(index, {'value': values[index], 'method': WIDTH_METHOD})
                            row['depth_version'] = WIDTH_METHOD
                            row['depth_error'] = None
                            restored += 1
                    self.load_message = '已恢复 BRep 宽度缓存 %d 项' % restored
                except Exception as exc:
                    self.load_message = '宽度缓存未恢复：' + str(exc)
            self.loaded.emit((rows, None))
        except InterruptedError as exc:
            self.load_message = str(exc)
            self.loaded.emit((None, None))
        except Exception:
            self.loaded.emit((None, traceback.format_exc()))


class WidthWorker(QtCore.QThread):
    batch = QtCore.Signal(object)
    progress = QtCore.Signal(str)
    error = QtCore.Signal(str)

    def __init__(self, entries, fixed_frame, cache):
        super().__init__()
        self.entries = entries
        self.fixed_frame = fixed_frame
        self.cache = cache
        self.save_error = None
        self.fatal_error = None

    def run(self):
        pending = {}
        def flush():
            if not pending:
                return
            details = {index: item['depth'] for index, item in pending.items() if item['depth'] is not None}
            if details:
                try:
                    self.cache.save_details('brep', details)
                except Exception as exc:
                    self.save_error = str(exc)
                    self.error.emit('宽度缓存保存失败：' + self.save_error)
            self.batch.emit(dict(pending))
            pending.clear()
        try:
            self.cache._check_snapshot()
            with closing(sqlite3.connect(self.cache.snapshot.resolve().as_uri()+'?mode=ro', uri=True)) as db:
                work_blob = db.execute("SELECT value FROM metadata WHERE key='workpiece'").fetchone()
                if not work_blob:
                    raise ValueError('快照缺少工件 BRep')
                work = cq.Shape.importBrep(io.BytesIO(work_blob[0]))
                for position, entry in enumerate(self.entries, 1):
                    if self.isInterruptionRequested():
                        break
                    index = entry['_result_id']
                    self.cache._check_snapshot()
                    try:
                        blob = db.execute('SELECT common FROM results WHERE id=?', (index,)).fetchone()
                        if not blob or not blob[0]:
                            raise ValueError('快照缺少重合体')
                        row = dict(entry, workpiece=work, common=cq.Shape.importBrep(io.BytesIO(blob[0])))
                        depth, _ = analyze_width(row, self.fixed_frame)
                        pending[index] = {'depth': depth, 'error': None}
                    except Exception as exc:
                        pending[index] = {'depth': None, 'error': str(exc)}
                    if len(pending) >= 25:
                        flush()
                    self.progress.emit('正在计算 BRep 宽度 %d / %d' % (position, len(self.entries)))
            flush()
        except Exception as exc:
            flush()
            self.fatal_error = str(exc)
            self.error.emit('宽度计算失败：' + self.fatal_error)


class Detector(QtCore.QThread):
    done = QtCore.Signal(object)
    progress = QtCore.Signal(str)

    def __init__(self, operations, shapes, fixed_frame, source=''):
        super().__init__()
        self.operations = operations
        self.shapes = shapes
        self.fixed_frame = fixed_frame
        self.source = source
        self.save_message = ''
        self.width_calculator = None
        self.operation_completed = None

    def _registered_sweep(self, shape, operation):
        target_layer = str(self.fixed_frame.get('target_layer', 36))
        matrix = operation_display_matrix(self.fixed_frame, target_layer, operation)
        return _rigid(shape, matrix[:3, :3], matrix[:3, 3])

    def _width(self, row, operation, motions):
        calculate_width(row, operation, motions, self.fixed_frame, self.width_calculator)

    def run(self):
        results = []
        sweep_cache = SweepCache()
        try:
            for op in self.operations:
                if self.isInterruptionRequested():
                    break
                name = op.get('name', '')
                work = None
                op_started = time.perf_counter()
                first_result = len(results)
                try:
                    if not self.fixed_frame:
                        raise ValueError('工序没有可用的夹位配准')
                    instances = registered_reference_instances(self.fixed_frame)
                    body_ids = list(dict.fromkeys(item['body_id'] for item in instances))
                    missing = [body_id for body_id in body_ids if body_id not in self.shapes]
                    if not body_ids or missing:
                        raise ValueError('参考夹位工件 BRep 未完整加载：' + ', '.join(missing or body_ids))
                    targets = [
                        _rigid(self.shapes[item['body_id']], item['matrix'][:3, :3], item['matrix'][:3, 3])
                        for item in instances
                    ]
                    work = targets[0] if len(targets) == 1 else cq.Compound.makeCompound(targets)
                    if op.get('warnings'):
                        raise ValueError('CLSF contains unsupported records')
                    tool = cutter_tool(op)
                    hole = any('铣孔' in str(x) for x in [name, *op.get('groups', [])])
                    motions = merge_lines(op.get('motions', []))
                    if hole:
                        self.progress.emit(name+'  投影包络')
                        sweep = self._registered_sweep(
                            transformed(hole_envelope(motions, tool), op.get('msys')), op,
                        )
                        obj, volume = projected_common(sweep, work)
                        row = dict(
                            sweep_algorithm='projected_path_v1',
                            name=name, kind='铣孔整体投影', lines='全工序', sweep=sweep,
                            common=obj if volume > 1e-12 else None, volume=volume,
                            status='可能干涉' if volume > 1e-12 else '未发现正体积交集',
                            workpiece=work, operation=op,
                            path_motions=[motion for motion in motions if not motion.get('rapid')],
                        )
                        self._width(row, op, motions)
                        results.append(row)
                        continue

                    for i, motion in enumerate(motions):
                        if self.isInterruptionRequested():
                            break
                        if motion.get('rapid'):
                            continue
                        self.progress.emit(name+'  %d / %d' % (i+1, len(motions)))
                        row = dict(
                            name=name, kind=motion.get('kind', ''),
                            lines=str(motion.get('source_lines', [])), sweep=None,
                            common=None, volume=None, status='', workpiece=work,
                            operation=op, path_motions=[motion],
                        )
                        try:
                            if motion.get('kind') not in LINE and motion.get('kind') not in ('圆弧', '整圆'):
                                raise ValueError('尚不支持此路径')
                            sweep = self._registered_sweep(
                                transformed(sweep_cache.sweep(motion, tool), op.get('msys')), op,
                            )
                            obj, volume = common(sweep, work)
                            row.update(
                                sweep=sweep, common=obj if volume > 1e-12 else None,
                                volume=volume,
                                status='干涉' if volume > 1e-12 else '未发现正体积交集',
                            )
                            self._width(row, op, [motion])
                        except Exception as error:
                            row['status'] = '未计算: '+str(error)
                        results.append(row)
                except Exception as error:
                    results.append(dict(
                        name=name, kind='', lines='', sweep=None, common=None,
                        volume=None, status='未计算: '+str(error), workpiece=work, operation=op,
                    ))
                finally:
                    if self.operation_completed is not None and not self.isInterruptionRequested():
                        try:
                            self.operation_completed(op, results[first_result:], time.perf_counter() - op_started)
                        except Exception as exc:
                            self.progress.emit('工序计时记录失败: ' + str(exc))
            if results and self.source and not self.isInterruptionRequested():
                try:
                    self.progress.emit('正在保存检测结果…')
                    path = save_results(self.source, self.fixed_frame, results,
                        lambda n, total: self.progress.emit('正在保存结果 %d / %d' % (n, total)),
                        self.isInterruptionRequested)
                    self.save_message = '结果已保存'
                except InterruptedError:
                    self.save_message = '已取消保存，保留上一次结果'
                except Exception as exc:
                    self.save_message = '保存失败：' + str(exc)
            self.done.emit((results, self.isInterruptionRequested(), None))
        except Exception:
            self.done.emit(([], False, traceback.format_exc()))


class Window(base.Window):
    def __init__(self):
        self.brep_shapes = {}
        self.brep_source = ''
        self.brep_loader = None
        self.result_loader = None
        self.detector = None
        self.width_worker = None
        self.width_cache = None
        self.sweep_worker = None
        self._sweep_pending = None
        self._sweep_generation = 0
        self._rebuilt_sweeps = OrderedDict()
        self._projection_data = None
        self._projection_row = None
        self._projection_path_actor = None
        self._projection_camera_ready = False
        self._saved_right_camera = None
        super().__init__(settings_path=ROOT/'test_GGCheck'/'.settings.ini')
        self.setWindowTitle('BRep 刀路干涉检测')
        self.check_rows = []
        self._result_path_actors = []
        root = self.centralWidget().layout()
        view_layout = self.view.parentWidget().layout()
        fit_buttons = [button for button in self.view.findChildren(QtWidgets.QPushButton)
                       if button.text() == '适合窗口']
        views = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        view_layout.replaceWidget(self.view, views)
        toolbar = self.view.layout().itemAt(0).layout()
        self.view.layout().removeItem(toolbar)
        view_layout.insertLayout(view_layout.indexOf(views), toolbar)
        views.addWidget(self.view)
        panel = QtWidgets.QWidget()
        panel_layout = QtWidgets.QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        self.common_label = QtWidgets.QLabel('重合体 · 选择检测结果')
        common_header = QtWidgets.QHBoxLayout()
        common_header.addWidget(self.common_label, 1)
        self.link_views = QtWidgets.QCheckBox('视图联动')
        self.link_views.setChecked(True)
        common_header.addWidget(self.link_views)
        self.show_all_common = QtWidgets.QCheckBox('显示筛选重合体')
        common_header.addWidget(self.show_all_common)
        self.show_common_workpiece = QtWidgets.QCheckBox('显示工件')
        common_header.addWidget(self.show_common_workpiece)
        self.projection_toggle = QtWidgets.QCheckBox('二维投影')
        common_header.addWidget(self.projection_toggle)
        self.focus_projection = QtWidgets.QCheckBox('定位宽度')
        self.focus_projection.setChecked(True)
        self.focus_projection.setEnabled(False)
        common_header.addWidget(self.focus_projection)
        common_fit = QtWidgets.QPushButton('适合窗口')
        common_header.addWidget(common_fit)
        toolbar.addLayout(common_header)
        renderer = visual.vtkRenderer()
        renderer.SetBackground(.92, .95, .98)
        viewer = visual.SmoothInteractor(panel, renderer)
        viewer.GetRenderWindow().SetMultiSamples(0)
        viewer.GetRenderWindow().AddRenderer(renderer)
        viewer.Initialize()
        panel_layout.addWidget(viewer, 1)
        views.addWidget(panel)
        views.setStretchFactor(0, 1)
        views.setStretchFactor(1, 1)
        views.setSizes([500, 500])
        self.result_renderers = [self.view.renderer, renderer]
        self.result_viewers = [self.view.viewer, viewer]
        self.common_picker = vtkCellPicker()
        self.common_picker.SetTolerance(.005)
        self.common_picker.PickFromListOn()
        self._common_cell_rows = []
        self._single_common_row = None
        viewer.pointClicked.connect(self.pick_common)
        self._result_camera_ready = [False, False]
        self._syncing_cameras = False
        self._all_common_actor = None
        self._all_common_cells = []
        self._common_workpiece_actors = None
        for result_renderer in self.result_renderers:
            result_renderer.GetActiveCamera().ParallelProjectionOn()
        def fit_common():
            if renderer.VisibleActorCount():
                if self.projection_toggle.isChecked():
                    self.fit_projection_view()
                else:
                    renderer.ResetCamera()
                renderer.ResetCameraClippingRange()
                viewer.GetRenderWindow().Render()
                self._result_camera_ready[1] = True
                self.sync_cameras(1)
        common_fit.clicked.connect(fit_common)
        self.result_viewers[0].cameraChanged.connect(lambda: self.sync_cameras(0))
        self.result_viewers[1].cameraChanged.connect(lambda: self.sync_cameras(1))
        self.link_views.toggled.connect(lambda enabled: self.sync_cameras(0) if enabled else None)
        for button in fit_buttons:
            button.clicked.connect(lambda: self.sync_cameras(0))
        self.table.hide()
        filter_row = self.summary.parentWidget().layout().itemAt(0).layout()
        self.tool_button = QtWidgets.QPushButton('刀具：选择具体工序')
        self.tool_button.setMaximumWidth(205)
        self.tool_button.clicked.connect(self.show_tool_details)
        filter_row.insertWidget(1, self.tool_button)
        self._tool_operation = None
        self.ops.currentItemChanged.connect(lambda *_: self.update_tool_info(False))
        row = QtWidgets.QHBoxLayout()
        self.source_hint = QtWidgets.QLabel('检测工件：读取 PRT 后自动预载实体 BRep')
        self.source_hint.setToolTip('参考几何取自一个配准夹位，并保留该夹位下的全部工件实体；其他夹位只变换刀路，不重复加载工件。')
        row.addWidget(self.source_hint)
        root.removeWidget(self.status)
        row.addWidget(self.status, 1)
        self.detect = QtWidgets.QPushButton('检测所选工序')
        self.detect.setEnabled(False)
        self.detect.clicked.connect(self.start_check)
        row.addWidget(self.detect)
        self.detect_elapsed = QtWidgets.QLabel('检测耗时：--')
        self.detect_elapsed.setToolTip('从点击检测所选工序并通过检查开始，至本次检测及结果保存结束；不包含 PRT 读取和 BRep 预加载。')
        row.addWidget(self.detect_elapsed)
        self._detection_clock = QtCore.QElapsedTimer()
        self._detection_tick = QtCore.QTimer(self)
        self._detection_tick.setInterval(200)
        self._detection_tick.timeout.connect(self._update_detection_elapsed)
        self.stop = QtWidgets.QPushButton('取消检测')
        self.stop.setEnabled(False)
        self.stop.clicked.connect(self.stop_check)
        row.addWidget(self.stop)
        root.insertLayout(2, row)

        result_panel = QtWidgets.QWidget()
        result_layout = QtWidgets.QVBoxLayout(result_panel)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_controls = QtWidgets.QHBoxLayout()
        result_controls.addWidget(QtWidgets.QLabel('检测结果'))
        self.result_filter = QtWidgets.QComboBox()
        for label, value in [('全部', 'all'), ('干涉', 'interference'),
                             ('可能干涉', 'possible'), ('未发现干涉', 'clear'),
                             ('未计算', 'uncomputed'), ('宽度未计算', 'depth_missing')]:
            self.result_filter.addItem(label, value)
        result_controls.addWidget(self.result_filter)
        self.result_search = QtWidgets.QLineEdit()
        self.result_search.setPlaceholderText('搜索工序名称')
        self.result_search.setClearButtonEnabled(True)
        self.result_search.setMaximumWidth(220)
        result_controls.addWidget(self.result_search)
        result_controls.addWidget(QtWidgets.QLabel('宽度阈值 / mm'))
        self.depth_threshold = QtWidgets.QDoubleSpinBox()
        self.depth_threshold.setDecimals(9)
        self.depth_threshold.setRange(0, 1000000)
        self.depth_threshold.setSingleStep(.001)
        self.depth_threshold.setMaximumWidth(130)
        self.depth_threshold.setValue(0.)
        self.depth_threshold.setToolTip('阈值为 0 时显示所有重合体；大于 0 时显示估算宽度大于或等于阈值的重合体。')
        result_controls.addWidget(self.depth_threshold)
        self.result_count = QtWidgets.QLabel('显示 0 / 0 项')
        result_controls.addWidget(self.result_count)
        self.calculate_widths = QtWidgets.QPushButton('计算全部宽度')
        self.calculate_widths.setEnabled(False)
        self.calculate_widths.clicked.connect(self.start_widths)
        result_controls.addWidget(self.calculate_widths)
        self.cancel_widths = QtWidgets.QPushButton('取消宽度计算')
        self.cancel_widths.setEnabled(False)
        self.cancel_widths.clicked.connect(self.stop_widths)
        result_controls.addWidget(self.cancel_widths)
        result_controls.addStretch()
        result_layout.addLayout(result_controls)
        self.results = QtWidgets.QTableWidget(0, 6)
        self.results.setHorizontalHeaderLabels(['工序', '原始行', '类型', '结果', '体积 mm³', '嵌入宽度估算 mm'])
        self.results.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results.horizontalHeader().setStretchLastSection(True)
        self.results.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.results.itemSelectionChanged.connect(self.show_result)
        self.results.itemSelectionChanged.connect(lambda: self.update_tool_info(True))
        self.view.frame_mode.currentIndexChanged.connect(self.show_result)
        self.show_all_common.toggled.connect(self.refresh_common)
        self.show_common_workpiece.toggled.connect(self.refresh_common)
        self.projection_toggle.toggled.connect(self.toggle_projection)
        self.view.show_paths.toggled.connect(self.update_result_path_visibility)
        self.focus_projection.toggled.connect(lambda enabled: self.focus_projection_view() if enabled else self.fit_projection_view())
        self.ops.setHeaderLabels(['名称', '原始段数'])
        self.ops.headerItem().setToolTip(1, '原始导出运动段数，包含快速移动；检测时会合并连续共线的切削段。')
        result_layout.addWidget(self.results, 1)
        main_split = next(root.itemAt(i).widget() for i in range(root.count())
                          if isinstance(root.itemAt(i).widget(), QtWidgets.QSplitter))
        vertical_split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        root.replaceWidget(main_split, vertical_split)
        vertical_split.addWidget(main_split)
        vertical_split.addWidget(result_panel)
        vertical_split.setStretchFactor(0, 4)
        vertical_split.setStretchFactor(1, 1)
        vertical_split.setSizes([650, 200])
        self.result_filter.currentIndexChanged.connect(self.filter_results)
        self.result_search.textChanged.connect(self.filter_results)
        self.depth_threshold.valueChanged.connect(self.filter_results)
        self.filter_results()

    def update_tool_info(self, use_result=False):
        operation = None
        if use_result and hasattr(self, 'check_rows'):
            index = self.results.currentRow()
            if 0 <= index < len(self.check_rows):
                row = self.check_rows[index]
                operation = row.get('operation')
                if not operation:
                    matches = [op for op in (self.result or {}).get('operations', [])
                               if op.get('name') == row.get('name')]
                    if len(matches) == 1:
                        operation = matches[0]
        if not operation and not use_result:
            item = self.ops.currentItem()
            key = item.data(0, QtCore.Qt.ItemDataRole.UserRole) if item else None
            operation = getattr(self, 'by_id', {}).get(key)
        self._tool_operation = operation
        summary, detail = describe_tool(operation)
        self.tool_button.setText(summary)
        self.tool_button.setToolTip(detail)

    def show_tool_details(self):
        _, detail = describe_tool(self._tool_operation)
        QtWidgets.QMessageBox.information(self, '工序刀具信息', detail)

    def invalidate_source(self, *args):
        super().invalidate_source(*args)
        if getattr(self, 'result_loader', None):
            self.result_loader.requestInterruption()
        if getattr(self, 'width_worker', None):
            self.width_worker.requestInterruption()
        if getattr(self, 'sweep_worker', None):
            self.sweep_worker.requestInterruption()
        self._sweep_generation += 1
        self._sweep_pending = None
        self._rebuilt_sweeps.clear()
        self.width_cache = None
        self._projection_data = None
        self._projection_row = None
        if hasattr(self, 'calculate_widths'):
            self.calculate_widths.setEnabled(False)
        self.brep_shapes = {}
        self.brep_source = ''
        if hasattr(self, 'tool_button'):
            self._tool_operation = None
            summary, detail = describe_tool(None)
            self.tool_button.setText(summary)
            self.tool_button.setToolTip(detail)
        if hasattr(self, 'source_hint'):
            self.source_hint.setText('检测工件：读取 PRT 后自动预载实体 BRep')
        if hasattr(self, 'detect'):
            self.detect.setEnabled(False)
        if hasattr(self, 'view') and hasattr(self.view, 'set_brep_bodies'):
            self.view.set_brep_bodies({})
        if hasattr(self, 'result_renderers'):
            self._result_camera_ready = [False, False]
            self._all_common_actor = None
            self._all_common_cells = []
            self._common_workpiece_actors = None
            self.check_rows = []
            self.results.setRowCount(0)
            self.filter_results()
            self.result_renderers[1].RemoveAllViewProps()
            self.common_label.setText('重合体 · 选择检测结果')
            self.result_viewers[1].GetRenderWindow().Render()

    def complete(self, payload):
        super().complete(payload)
        if payload[0] == 'ok' and self.result is not None:
            self.start_brep_load()

    def finished(self):
        super().finished()
        if self.brep_loader is not None:
            self.start_button.setEnabled(False)

    def start_brep_load(self):
        source = Path(str(self.result.get('source', '')))
        exe = shutil.which('run_journal.exe')
        if source.suffix.lower() != '.prt' or not source.is_file():
            self.status.setText('分类已读取，但找不到原始 PRT，无法预载 BRep')
            self._show_diagnostic('PRT BRep 预读失败', str(source))
            return
        if not exe:
            self.status.setText('分类已读取，但找不到 NX STEP214 翻译器')
            self._show_diagnostic('PRT BRep 预读失败', 'PATH 中找不到 run_journal.exe')
            return

        self.brep_shapes = {}
        self.brep_source = ''
        self.detect.setEnabled(False)
        self.source_hint.setText('检测工件：正在从原始 PRT 预载实体 BRep…')
        self.status.setText('正在读取原始 PRT 的实体 BRep')
        self.brep_loader = BrepLoader(
            str(source), exe, self.result.get('body_metadata', {}),
            self.result.get('display_bodies', {}),
            self.result.get('fixed_frame'),
        )
        self.brep_loader.progress.connect(self.status.setText)
        self.brep_loader.loaded.connect(self.complete_brep_load)
        self.brep_loader.finished.connect(self.brep_load_finished)
        self.brep_loader.start()

    def complete_brep_load(self, payload):
        shapes, error = payload
        expected_source = str((self.result or {}).get('source', ''))
        if not expected_source or expected_source != self.brep_loader.source_prt:
            return
        if error:
            self.brep_shapes = {}
            self.brep_source = ''
            self.source_hint.setText('检测工件：PRT BRep 预读失败')
            self.status.setText('PRT BRep 预读失败；刀路视图仍可用')
            self._show_diagnostic('PRT BRep 预读失败', error)
            return
        self.brep_shapes = shapes or {}
        self.brep_source = expected_source
        self._common_workpiece_actors = None
        self.view.set_brep_bodies(self.brep_shapes)
        if self.show_common_workpiece.isChecked():
            self.refresh_common()
        reference_count = len(registered_reference_instances(self.result.get('fixed_frame')))
        self.source_hint.setText('检测工件：已预载 %d 个参考夹位实体 BRep' % reference_count)
        self.source_hint.setToolTip('已加载配准参考夹位下的全部实体；其他夹位的刀路统一变换到参考坐标，与这些实体显示和检测。')
        self.status.setText('PRT 工件 BRep 已预载；选择工序后可检测')
        self.start_result_load(expected_source)

    def start_result_load(self, source):
        self.detect.setEnabled(False)
        self.start_button.setEnabled(False)
        self.stop.setEnabled(True)
        self.result_loader = ResultLoader(source, self.result.get('fixed_frame'))
        self.result_loader.progress.connect(self.status.setText)
        self.result_loader.loaded.connect(self.complete_result_load)
        self.result_loader.finished.connect(self.result_load_finished)
        self.result_loader.start()

    def complete_result_load(self, payload):
        rows, error = payload
        if not self.result_loader or self.result_loader.source != str((self.result or {}).get('source', '')):
            return
        if error:
            self.status.setText('历史结果无法恢复；可重新检测')
            self._show_diagnostic('历史结果无法恢复', error)
        elif rows is not None:
            self.width_cache = self.result_loader.width_cache
            self.complete_check((rows, False, None))
            extra = self.result_loader.load_message
            legacy_count = sum(row.get('kind') == '铣孔整体投影' and not row.get('sweep_algorithm') for row in rows)
            if legacy_count:
                extra = (extra + '；' if extra else '') + '其中 %d 项铣孔结果使用旧包络，请重新检测' % legacy_count
            self.status.setText('已恢复上次检测结果，共 %d 项%s' % (len(rows), '；'+extra if extra else ''))
        else:
            self.status.setText(self.result_loader.load_message or '未发现已保存结果；选择工序后可检测')

    def result_load_finished(self):
        loader = self.result_loader
        self.result_loader = None
        if loader is not None:
            loader.deleteLater()
        self.stop.setEnabled(bool(self.detector))
        if self.worker is None and self.brep_loader is None:
            self.start_button.setEnabled(True)
        self.detect.setEnabled(bool(self.brep_shapes) and not self.detector and not self.width_worker)
        self._resume_pending_sweep()

    def brep_load_finished(self):
        loader = self.brep_loader
        self.brep_loader = None
        if loader is not None:
            loader.deleteLater()
        if self.worker is None and self.result_loader is None:
            self.start_button.setEnabled(True)

    def _show_diagnostic(self, title, detail):
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Critical)
        box.setWindowTitle(title)
        box.setText(title)
        box.setDetailedText(str(detail)[-12000:])
        box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Ok)
        box.exec()

    def start_check(self):
        if self.detector:
            return
        if self.width_worker:
            self.status.setText('请先取消或等待宽度计算结束')
            return
        if self.sweep_worker:
            self.status.setText('正在重建扫掠体，请稍候')
            return
        source = Path(str((self.result or {}).get('source', '')))
        if not self.selected_ops or source.suffix.lower() != '.prt' or not source.is_file():
            self.status.setText('请读取原始 PRT 并在工艺树中选择工序')
            return
        if self.brep_loader is not None:
            self.status.setText('正在预载 PRT BRep，请稍候')
            return
        if self.result_loader is not None:
            self.status.setText('正在恢复历史结果，请稍候')
            return
        if not self.brep_shapes or self.brep_source != str(source):
            self.status.setText('此 PRT 的实体 BRep 尚未成功预载；请重新读取 PRT')
            return

        operations = (self.result or {}).get('operations')
        self._detection_record_context = {
            'source': str(source),
            'selected_count': len(self.selected_ops),
            'total_count': len(operations) if isinstance(operations, list) else None,
            'motion_count': sum(len(op.get('motions', [])) for op in self.selected_ops),
        }
        self._start_detection_elapsed()
        self.results.setRowCount(0)
        self.check_rows = []
        self._sweep_generation += 1
        self._sweep_pending = None
        self._rebuilt_sweeps.clear()
        self.width_cache = None
        self.calculate_widths.setEnabled(False)
        self.filter_results()
        self._all_common_actor = None
        self._all_common_cells = []
        self.refresh_common()
        self.detect.setEnabled(False)
        self.stop.setEnabled(True)
        self.detector = Detector(
            list(self.selected_ops), dict(self.brep_shapes), self.result.get('fixed_frame'), str(source),
        )
        self.detector.progress.connect(self.status.setText)
        self.detector.done.connect(self._detection_done)
        self.detector.finished.connect(self.check_finished)
        self.detector.start()

    @staticmethod
    def _format_detection_elapsed(milliseconds):
        tenths = max(0, int(milliseconds)) // 100
        hours, remainder = divmod(tenths, 36000)
        minutes, remainder = divmod(remainder, 600)
        seconds, tenth = divmod(remainder, 10)
        if hours:
            return '%d:%02d:%02d.%d' % (hours, minutes, seconds, tenth)
        return '%02d:%02d.%d' % (minutes, seconds, tenth)

    def _start_detection_elapsed(self):
        self._detection_clock.start()
        self._update_detection_elapsed()
        self._detection_tick.start()

    def _update_detection_elapsed(self):
        if self._detection_clock.isValid():
            self.detect_elapsed.setText('检测耗时：' + self._format_detection_elapsed(self._detection_clock.elapsed()))

    def _detection_done(self, payload):
        self._detection_tick.stop()
        self._update_detection_elapsed()
        elapsed_ms = self._detection_clock.elapsed()
        history_error = None
        try:
            append_detection_record(self._detection_record_context, payload, elapsed_ms,
                                    self.detector.save_message if self.detector else '')
        except Exception as exc:
            history_error = str(exc)
        self.complete_check(payload)
        if history_error:
            self.status.setText(self.status.text() + '；耗时记录保存失败：' + history_error)

    def stop_check(self):
        if self.detector:
            self.detector.requestInterruption()
            self.status.setText('正在等待当前 BRep 导出或布尔运算结束')
        elif self.result_loader:
            self.result_loader.requestInterruption()
            self.status.setText('正在取消结果恢复或宽度重算，原保存结果不会被覆盖')

    def complete_check(self, data):
        self.check_rows, cancelled, error = data
        self._sweep_generation += 1
        self._sweep_pending = None
        self._rebuilt_sweeps.clear()
        if self.detector and self.detector.source != str((self.result or {}).get('source', '')):
            self.check_rows = []
            self.status.setText('检测期间输入已改变；结果未显示')
            return
        if error:
            self.status.setText('干涉计算失败；详细信息已打开')
            self._show_diagnostic('干涉计算失败', error)
            return
        if self.detector:
            self.width_cache = None
            if self.detector.save_message == '结果已保存':
                try:
                    self.width_cache = open_width_cache(self.detector.source)
                    details = {}
                    for index, row in enumerate(self.check_rows):
                        row['_result_id'] = index
                        if row.get('depth') is not None and row.get('depth_version') == WIDTH_METHOD:
                            details[index] = row['depth']
                    self.width_cache.save_details('brep', details)
                except Exception as exc:
                    self.width_cache = None
                    self.detector.save_message += '；宽度缓存未保存：' + str(exc)
        self.calculate_widths.setEnabled(bool(self.width_cache) and any(
            row.get('common') is not None and row.get('depth') is None for row in self.check_rows))
        self._all_common_actor = None
        self._all_common_cells = []
        self.results.setRowCount(len(self.check_rows))
        for i, row in enumerate(self.check_rows):
            depth = row.get('depth')
            depth_text = ('%.9g' % depth['value']) if depth else ('未计算' if row.get('common') is not None else '—')
            values = (row['name'], row['lines'], row['kind'], row['status'], row['volume'], depth_text)
            for j, value in enumerate(values):
                self.results.setItem(i, j, QtWidgets.QTableWidgetItem('' if value is None else str(value)))
            self.results.item(i, 3).setToolTip(str(row.get('status') or ''))
            if row.get('depth_error'):
                self.results.item(i, 5).setToolTip(str(row['depth_error']))
            elif depth:
                self.results.item(i, 5).setToolTip('BRep 可见投影曲线采样估算；候选边界及全局最大值未保证。')
        self.filter_results()
        not_computed = sum(not has_sweep(row) for row in self.check_rows)
        width_count = sum(row.get('depth') is not None for row in self.check_rows)
        overlap_count = sum(row.get('common') is not None for row in self.check_rows)
        self.status.setText(
            ('已取消  ' if cancelled else '')+
            '结果 %d 项，未计算 %d 项；宽度估算 %d / %d%s' % (len(self.check_rows), not_computed,
                width_count, overlap_count,
                '；' + self.detector.save_message if self.detector and self.detector.save_message else '')
        )
        if self.show_all_common.isChecked():
            self.refresh_common()

    def check_finished(self):
        self.detector.deleteLater()
        self.detector = None
        self.stop.setEnabled(False)
        self.detect.setEnabled(bool(self.brep_shapes) and not self.result_loader and self.brep_source == str((self.result or {}).get('source', '')))
        self._resume_pending_sweep()

    def start_widths(self):
        if self.width_worker or self.detector or self.result_loader or self.sweep_worker or not self.width_cache:
            return
        entries = [{key: row.get(key) for key in ('_result_id', 'operation', 'path_motions')}
                   for row in self.check_rows if row.get('common') is not None and row.get('depth') is None
                   and row.get('_result_id') is not None]
        if not entries:
            self.status.setText('所有重合体均已有 BRep 宽度估算')
            return
        self._width_row_indices = {row.get('_result_id'): index for index, row in enumerate(self.check_rows)}
        self.width_worker = WidthWorker(entries, (self.result or {}).get('fixed_frame'), self.width_cache)
        self.width_worker.progress.connect(self.status.setText)
        self.width_worker.error.connect(self.status.setText)
        self.width_worker.batch.connect(self.receive_width_batch)
        self.width_worker.finished.connect(self.widths_finished)
        self.calculate_widths.setEnabled(False)
        self.cancel_widths.setEnabled(True)
        self.detect.setEnabled(False)
        self.start_button.setEnabled(False)
        self.width_worker.start()

    def stop_widths(self):
        if self.width_worker:
            self.width_worker.requestInterruption()
            self.cancel_widths.setEnabled(False)
            self.status.setText('正在停止宽度计算，已完成的结果会保存')

    def receive_width_batch(self, batch):
        if not self.width_worker or self.width_worker.cache is not self.width_cache:
            return
        for result_id, item in batch.items():
            index = self._width_row_indices.get(result_id)
            if index is None:
                continue
            row = self.check_rows[index]
            row['depth'] = item['depth']
            row['depth_error'] = item['error']
            row['depth_version'] = WIDTH_METHOD
            cell = self.results.item(index, 5)
            if cell is not None:
                cell.setText('%.9g' % item['depth']['value'] if item['depth'] else '未计算')
                cell.setToolTip(item['error'] or 'BRep 可见投影曲线采样估算；候选边界及全局最大值未保证。')
        self.filter_results()

    def widths_finished(self):
        worker = self.width_worker
        self.width_worker = None
        save_error = worker.save_error if worker else None
        fatal_error = worker.fatal_error if worker else None
        if worker:
            worker.deleteLater()
        self.cancel_widths.setEnabled(False)
        self.calculate_widths.setEnabled(bool(self.width_cache) and any(
            row.get('common') is not None and row.get('depth') is None for row in self.check_rows))
        if self.worker is None and self.brep_loader is None and self.result_loader is None:
            self.start_button.setEnabled(True)
        self.detect.setEnabled(bool(self.brep_shapes) and not self.detector and not self.result_loader)
        total = sum(row.get('common') is not None for row in self.check_rows)
        done = sum(row.get('common') is not None and row.get('depth') is not None for row in self.check_rows)
        suffix = ('；计算失败：' + fatal_error if fatal_error else '') + (
            '；缓存保存失败：' + save_error if save_error else '')
        self.status.setText('BRep 宽度估算 %d / %d；未计算项可再次尝试%s' % (done, total, suffix))
        self._resume_pending_sweep()

    def _sweep_operation(self, row):
        operation = dict(row.get('operation') or {})
        if operation.get('tool_dimensions'):
            return operation
        identifier = operation.get('identifier')
        matches = [op for op in (self.result or {}).get('operations', []) if op.get('identifier') == identifier]
        if not identifier or len(matches) != 1:
            raise ValueError('历史结果缺少刀具参数，无法匹配原始工序')
        original = matches[0]
        if (original.get('msys') != operation.get('msys') or
                str(original.get('fixture_layer')) != str(operation.get('fixture_layer'))):
            raise ValueError('历史工序坐标与当前工序不一致，无法重建扫掠体')
        if not original.get('tool_dimensions'):
            raise ValueError('当前工序缺少重建扫掠体所需的刀具参数')
        operation['tool_dimensions'] = original['tool_dimensions']
        return operation

    def _request_sweep(self, index):
        if not 0 <= index < len(self.check_rows):
            return
        row = self.check_rows[index]
        if row.get('sweep') is not None or not has_sweep(row) or row.get('_sweep_error'):
            return
        self._sweep_pending = (index, self._sweep_generation)
        if self.sweep_worker:
            if self.sweep_worker.index != index or self.sweep_worker.generation != self._sweep_generation:
                self.sweep_worker.requestInterruption()
            return
        if self.width_worker or self.detector or self.result_loader:
            return
        try:
            operation = self._sweep_operation(row)
        except Exception as exc:
            row['_sweep_error'] = str(exc)
            self._sweep_pending = None
            self.status.setText('扫掠体无法重建：' + str(exc))
            return
        self._sweep_pending = None
        self.sweep_worker = SweepRebuilder(index, self._sweep_generation, row,
                                           (self.result or {}).get('fixed_frame'), operation)
        self.sweep_worker.ready.connect(self._sweep_ready)
        self.sweep_worker.finished.connect(self._sweep_finished)
        self.detect.setEnabled(False)
        self.calculate_widths.setEnabled(False)
        self.start_button.setEnabled(False)
        self.status.setText('正在按已保存刀路重建当前扫掠体…')
        self.sweep_worker.start()

    def _sweep_ready(self, payload):
        index, generation, shape, error = payload
        if generation != self._sweep_generation or not 0 <= index < len(self.check_rows):
            return
        row = self.check_rows[index]
        if error:
            row['_sweep_error'] = error
            self.status.setText('扫掠体无法重建：' + error)
            return
        row['sweep'] = shape
        self._rebuilt_sweeps[index] = row
        self._rebuilt_sweeps.move_to_end(index)
        while len(self._rebuilt_sweeps) > 10:
            _, old = self._rebuilt_sweeps.popitem(last=False)
            old['sweep'] = None
        if self.results.currentRow() == index:
            self.status.setText('已重建当前扫掠体')
            self.show_result()

    def _sweep_finished(self):
        worker = self.sweep_worker
        self.sweep_worker = None
        if worker:
            worker.deleteLater()
        if self.worker is None and self.brep_loader is None and self.result_loader is None and self.width_worker is None:
            self.start_button.setEnabled(True)
        self.detect.setEnabled(bool(self.brep_shapes) and not self.detector and not self.result_loader and not self.width_worker)
        self.calculate_widths.setEnabled(bool(self.width_cache) and not self.width_worker and any(
            row.get('common') is not None and row.get('depth') is None for row in self.check_rows))
        self._resume_pending_sweep()

    def _resume_pending_sweep(self):
        pending = self._sweep_pending
        if pending is None:
            return
        index, generation = pending
        self._sweep_pending = None
        if generation == self._sweep_generation and self.results.currentRow() == index:
            self._request_sweep(index)

    def filter_results(self, *_args):
        category = self.result_filter.currentData()
        query = self.result_search.text().strip().casefold()
        shown = 0
        for i, row in enumerate(self.check_rows):
            status = str(row.get('status', ''))
            if not has_sweep(row):
                kind = 'uncomputed'
            elif status == '可能干涉':
                kind = 'possible'
            elif status == '干涉':
                kind = 'interference'
            else:
                kind = 'clear'
            category_match = (category == 'all' or category == kind or
                              category == 'depth_missing' and row.get('common') is not None and row.get('depth') is None)
            visible = category_match and query in str(row.get('name', '')).casefold()
            if category in ('all', 'interference', 'possible'):
                depth = row.get('depth')
                threshold = self.depth_threshold.value()
                visible = (visible and row.get('common') is not None and
                           (threshold == 0 or depth is not None and depth['value'] >= threshold))
            self.results.setRowHidden(i, not visible)
            shown += int(visible)
        missing = sum(row.get('common') is not None and row.get('depth') is None for row in self.check_rows)
        self.result_count.setText('显示 %d / %d 项 · 宽度未计算 %d 项' % (shown, len(self.check_rows), missing))
        current = self.results.currentRow()
        if current >= 0 and self.results.isRowHidden(current):
            self.results.clearSelection()
            self.results.setCurrentCell(-1, -1)
            if not self.show_all_common.isChecked():
                self.refresh_common()
        if self.show_all_common.isChecked():
            self._all_common_actor = None
            self._all_common_cells = []
            self.refresh_common()

    def sync_cameras(self, source):
        if self.projection_toggle.isChecked() or not self.link_views.isChecked() or self._syncing_cameras:
            return
        fixed = (self.result or {}).get('fixed_frame') or {}
        basis = str(self.view.frame_mode.currentData())
        values = fixed.get('display_bases', {}).get(basis)
        display = np.asarray(values, dtype=float) if values is not None else np.eye(4)
        matrix = np.linalg.inv(display) if source == 0 else display
        source_camera = self.result_renderers[source].GetActiveCamera()
        target_renderer = self.result_renderers[1 - source]
        target_camera = target_renderer.GetActiveCamera()
        self._syncing_cameras = True
        try:
            rotation, origin = matrix[:3, :3], matrix[:3, 3]
            target_camera.SetPosition(*(rotation @ np.asarray(source_camera.GetPosition()) + origin))
            target_camera.SetFocalPoint(*(rotation @ np.asarray(source_camera.GetFocalPoint()) + origin))
            target_camera.SetViewUp(*(rotation @ np.asarray(source_camera.GetViewUp())))
            target_camera.SetParallelProjection(source_camera.GetParallelProjection())
            target_camera.SetParallelScale(source_camera.GetParallelScale())
            target_camera.SetViewAngle(source_camera.GetViewAngle())
            target_renderer.ResetCameraClippingRange()
            self.result_viewers[1 - source].GetRenderWindow().Render()
            self._result_camera_ready[1 - source] = True
        finally:
            self._syncing_cameras = False

    def show_result(self):
        index = self.results.currentRow()
        if not 0 <= index < len(self.check_rows):
            return
        row = self.check_rows[index]
        if row.get('sweep') is None and has_sweep(row):
            self._request_sweep(index)
        left, right = self.result_renderers
        self.view._clear_hover(render=False)
        self.view._picker.InitializePickList()
        left.RemoveAllViewProps()
        self._result_path_actors = []
        self.view.body_actors = []
        fixed = (self.result or {}).get('fixed_frame') or {}
        basis = str(self.view.frame_mode.currentData())
        matrix_values = fixed.get('display_bases', {}).get(basis)
        display_matrix = np.asarray(matrix_values, dtype=float) if matrix_values is not None else np.eye(4)
        if row.get('workpiece') is not None:
            workpiece = _rigid(row['workpiece'], display_matrix[:3, :3], display_matrix[:3, 3])
            actor = actor_for(workpiece, (.6, .67, .75), .3)
            actor.SetVisibility(self.view.show_body.isChecked())
            self.view.body_actors.append(actor)
            left.AddActor(actor)
        if row.get('sweep') is not None:
            sweep = _rigid(row['sweep'], display_matrix[:3, :3], display_matrix[:3, 3])
            left.AddActor(actor_for(sweep, (.2, .45, .9), .55))
        operation = row.get('operation')
        if operation and row.get('path_motions'):
            try:
                rotation, origin = visual.frame(operation.get('msys'))
                matrix = operation_display_matrix(fixed, str(fixed.get('target_layer', 36)), operation)
                matrix = display_matrix @ matrix
                rotation = matrix[:3, :3] @ rotation
                origin = matrix[:3, :3] @ origin + matrix[:3, 3]
                for motion in row['path_motions']:
                    try:
                        points = _original_display_points(motion, rotation, origin)
                        if points is not None and len(points) >= 2:
                            actor = line_actor_for(points, width=3.0)
                            actor.SetVisibility(self.view.show_paths.isChecked())
                            self._result_path_actors.append(actor)
                            left.AddActor(actor)
                    except Exception:
                        continue
            except (ValueError, KeyError, TypeError):
                pass
        self.refresh_common(render=False)
        for index, (renderer, viewer) in enumerate(zip(self.result_renderers, self.result_viewers)):
            if index == 1 and self.projection_toggle.isChecked():
                if renderer.VisibleActorCount():
                    renderer.ResetCameraClippingRange()
                viewer.GetRenderWindow().Render()
                continue
            if renderer.VisibleActorCount():
                camera = renderer.GetActiveCamera()
                camera.ParallelProjectionOn()
                if not self._result_camera_ready[index]:
                    if index == 0 and self.view.has_camera:
                        self._result_camera_ready[index] = True
                    else:
                        camera.SetFocalPoint(0, 0, 0)
                        camera.SetPosition(1, -1, 1)
                        camera.SetViewUp(0, 0, 1)
                        renderer.ResetCamera()
                        self._result_camera_ready[index] = True
                renderer.ResetCameraClippingRange()
            viewer.GetRenderWindow().Render()
        self.sync_cameras(0)

    def update_result_path_visibility(self, visible):
        for actor in self._result_path_actors:
            actor.SetVisibility(visible)
        self.result_viewers[0].GetRenderWindow().Render()
        if self._projection_path_actor is not None and self.projection_toggle.isChecked():
            self._projection_path_actor.SetVisibility(visible)
            self.result_viewers[1].GetRenderWindow().Render()

    def toggle_projection(self, enabled):
        renderer = self.result_renderers[1]
        self.result_viewers[1].projection_2d = bool(enabled)
        if enabled:
            self._saved_right_camera = vtkCamera()
            self._saved_right_camera.DeepCopy(renderer.GetActiveCamera())
            self._projection_camera_ready = False
        elif self._saved_right_camera is not None:
            renderer.GetActiveCamera().DeepCopy(self._saved_right_camera)
            self._saved_right_camera = None
        self.link_views.setEnabled(not enabled)
        self.show_all_common.setEnabled(not enabled)
        self.show_common_workpiece.setEnabled(not enabled)
        self.focus_projection.setEnabled(enabled)
        self.refresh_common()

    def fit_projection_view(self):
        if not self.projection_toggle.isChecked() or self._projection_data is None:
            return
        viewer, renderer = self.result_viewers[1], self.result_renderers[1]
        aspect = max(viewer.width(), 1) / max(viewer.height(), 1)
        center, scale = projection_fit_frame(self._projection_data, aspect)
        camera = renderer.GetActiveCamera()
        camera.ParallelProjectionOn()
        camera.SetFocalPoint(float(center[0]), float(center[1]), 0.)
        camera.SetPosition(float(center[0]), float(center[1]), 1.)
        camera.SetViewUp(0, 1, 0)
        camera.SetParallelScale(scale)
        keep_projection_in_clip_range(renderer)
        viewer.GetRenderWindow().Render()

    def focus_projection_view(self):
        if not self.projection_toggle.isChecked() or self._projection_data is None:
            return
        data = self._projection_data
        point, boundary = data['point'], data['boundary_point']
        center = (point + boundary) / 2.
        span = np.ptp(data['vertices'][:, :2], axis=0)
        viewer, renderer = self.result_viewers[1], self.result_renderers[1]
        camera = renderer.GetActiveCamera()
        camera.ParallelProjectionOn(); camera.SetFocalPoint(float(center[0]), float(center[1]), 0.)
        camera.SetPosition(float(center[0]), float(center[1]), 1.); camera.SetViewUp(0, 1, 0)
        aspect = max(viewer.width(), 1) / max(viewer.height(), 1)
        camera.SetParallelScale(max(abs(point[1]-boundary[1]), abs(point[0]-boundary[0])/aspect,
                                    float(max(span))*.04, 1e-5)*1.5)
        keep_projection_in_clip_range(renderer); viewer.GetRenderWindow().Render()

    def render_projection(self, render=True):
        right, viewer = self.result_renderers[1], self.result_viewers[1]
        right.RemoveAllViewProps()
        self._projection_path_actor = None
        self.common_picker.InitializePickList()
        index = self.results.currentRow()
        row = self.check_rows[index] if 0 <= index < len(self.check_rows) else None
        if not row or row.get('common') is None:
            self.common_label.setText('二维投影 · 请选择有重合体的结果')
        else:
            try:
                new_projection = self._projection_row is not row
                if new_projection:
                    was_missing = row.get('depth') is None
                    depth, data = analyze_width(row, (self.result or {}).get('fixed_frame'))
                    self._projection_data, self._projection_row = data, row
                    row['depth'], row['depth_error'], row['depth_version'] = depth, None, WIDTH_METHOD
                    cell = self.results.item(index, 5)
                    if cell:
                        cell.setText('%.9g' % depth['value'])
                        cell.setToolTip('BRep 可见投影曲线采样估算；候选边界及全局最大值未保证。')
                    if self.width_cache and row.get('_result_id') is not None:
                        try:
                            self.width_cache.save_details('brep', {row['_result_id']: depth})
                        except Exception as exc:
                            self.status.setText('宽度缓存保存失败：' + str(exc))
                    if was_missing:
                        QtCore.QTimer.singleShot(0, self.filter_results)
                data = self._projection_data
                for edge in data['projected_edges']:
                    right.AddActor(line_actor_for([(x, y, .01) for x, y in edge], (.92, .22, .17), 3.))
                for edge in data['edges']:
                    right.AddActor(line_actor_for([(x, y, .02) for x, y in edge], (.1, .65, .25), 3.))
                self._projection_path_actor = line_actor_for([(x, y, .03) for x, y in data['path']], (.15, .36, .95), 2.)
                self._projection_path_actor.SetVisibility(self.view.show_paths.isChecked())
                right.AddActor(self._projection_path_actor)
                p, q = data['point'], data['boundary_point']
                right.AddActor(line_actor_for([(p[0], p[1], .04), (q[0], q[1], .04)], (1., .65, 0.), 4.))
                self.common_label.setText('二维投影 · 宽度估算 %.9g mm' % data['value'])
                if not self._projection_camera_ready:
                    camera = right.GetActiveCamera()
                    camera.ParallelProjectionOn(); camera.SetPosition(0, 0, 1)
                    camera.SetFocalPoint(0, 0, 0); camera.SetViewUp(0, 1, 0)
                    right.ResetCamera()
                    self._projection_camera_ready = True
                    new_projection = True
                if new_projection and self.focus_projection.isChecked():
                    self.focus_projection_view()
                right.ResetCameraClippingRange()
            except Exception as exc:
                self._projection_data = None
                self._projection_row = None
                self.common_label.setText('二维投影未计算：' + str(exc))
        if render:
            viewer.GetRenderWindow().Render()

    def refresh_common(self, *_args, render=True):
        if self.projection_toggle.isChecked():
            self.render_projection(render=render)
            return
        right = self.result_renderers[1]
        right.RemoveAllViewProps()
        self._projection_path_actor = None
        self.common_picker.InitializePickList()
        self._common_cell_rows = []
        self._single_common_row = None
        if self.show_common_workpiece.isChecked() and self.brep_shapes:
            if self._common_workpiece_actors is None:
                self._common_workpiece_actors = []
                for instance in registered_reference_instances((self.result or {}).get('fixed_frame')):
                    shape = self.brep_shapes.get(instance['body_id'])
                    if shape is not None:
                        matrix = instance['matrix']
                        placed = _rigid(shape, matrix[:3, :3], matrix[:3, 3])
                        self._common_workpiece_actors.append(actor_for(placed, (.6, .67, .75), .22))
            for actor in self._common_workpiece_actors:
                right.AddActor(actor)
        if self.show_all_common.isChecked():
            visible_indices = {index for index, row in enumerate(self.check_rows)
                               if row.get('common') is not None and not self.results.isRowHidden(index)}
            commons = [self.check_rows[index]['common'] for index in visible_indices]
            if commons:
                if self._all_common_actor is None:
                    self._all_common_actor, self._all_common_cells = common_actor_for(self.check_rows, visible_indices)
                right.AddActor(self._all_common_actor)
                self.common_picker.AddPickList(self._all_common_actor)
                self._common_cell_rows = self._all_common_cells
            selected = self.results.currentRow()
            current = self.check_rows[selected] if 0 <= selected < len(self.check_rows) else None
            width = current.get('depth') if current else None
            if width and current.get('common') is not None:
                if width.get('point') is not None and width.get('boundary_point') is not None:
                    right.AddActor(line_actor_for([width['point'], width['boundary_point']], (1., .8, .05), 4.))
                suffix = ' · 当前宽度估算 %.9g mm' % width['value']
            elif current and current.get('common') is not None:
                suffix = ' · 当前宽度未计算'
            else:
                suffix = ''
            self.common_label.setText('筛选重合体 · %d 项%s' % (len(commons), suffix))
        else:
            index = self.results.currentRow()
            row = self.check_rows[index] if 0 <= index < len(self.check_rows) else None
            if row and row.get('common') is not None:
                actor = actor_for(row['common'], (.9, .1, .1), 1.)
                right.AddActor(actor)
                self.common_picker.AddPickList(actor)
                self._single_common_row = index
                width = row.get('depth')
                if width:
                    if width.get('point') is not None and width.get('boundary_point') is not None:
                        right.AddActor(line_actor_for([width['point'], width['boundary_point']], (1., .8, .05), 4.))
                    depth_text = '宽度估算 %.9g mm' % width['value']
                    if width.get('point') is None or width.get('boundary_point') is None:
                        depth_text += ' · 切换二维投影查看距离'
                else:
                    depth_text = '宽度未计算'
                self.common_label.setText('重合体 · 体积 %.8g mm³ · %s' % (row['volume'], depth_text))
            elif row:
                self.common_label.setText('重合体 · ' + ('未计算' if not has_sweep(row) else '无正体积交集'))
            else:
                self.common_label.setText('重合体 · 选择检测结果')
        if render:
            if right.VisibleActorCount() and not self._result_camera_ready[1]:
                camera = right.GetActiveCamera()
                camera.SetFocalPoint(0, 0, 0)
                camera.SetPosition(1, -1, 1)
                camera.SetViewUp(0, 0, 1)
                right.ResetCamera()
                self._result_camera_ready[1] = True
            right.ResetCameraClippingRange()
            self.result_viewers[1].GetRenderWindow().Render()
            if self.link_views.isChecked():
                self.sync_cameras(0)

    def pick_common(self, x, y):
        viewer = self.result_viewers[1]
        width, height = viewer.GetRenderWindow().GetSize()
        px = x * width / max(viewer.width(), 1)
        py = height - y * height / max(viewer.height(), 1)
        if not self.common_picker.Pick(px, py, 0, self.result_renderers[1]):
            return
        if self.show_all_common.isChecked():
            cell = self.common_picker.GetCellId()
            index = self._common_cell_rows[cell] if 0 <= cell < len(self._common_cell_rows) else None
        else:
            index = self._single_common_row
        if index is None or not 0 <= index < len(self.check_rows):
            return
        if self.results.isRowHidden(index):
            self.result_search.clear()
            row = self.check_rows[index]
            if row.get('depth') is None:
                self.result_filter.setCurrentIndex(self.result_filter.findData('depth_missing'))
            else:
                self.depth_threshold.setValue(0.)
                self.result_filter.setCurrentIndex(0)
                if self.results.isRowHidden(index):
                    self.results.setRowHidden(index, False)
        operation = self.check_rows[index].get('operation') or {}
        identifier = operation.get('identifier')
        if identifier:
            iterator = QtWidgets.QTreeWidgetItemIterator(self.ops)
            while iterator.value():
                item = iterator.value()
                if item.data(0, QtCore.Qt.ItemDataRole.UserRole) == identifier:
                    parent = item.parent()
                    while parent is not None:
                        parent.setExpanded(True)
                        parent = parent.parent()
                    self.ops.setCurrentItem(item)
                    self.ops.scrollToItem(item)
                    break
                iterator += 1
        self.results.selectRow(index)
        item = self.results.item(index, 0)
        if item:
            self.results.scrollToItem(item, QtWidgets.QAbstractItemView.ScrollHint.PositionAtCenter)
        self.show_result()

    def closeEvent(self, event):
        if self.detector or self.brep_loader or self.result_loader or self.width_worker or self.sweep_worker:
            event.ignore()
            self.status.setText('请等待当前 BRep 读取、检测或宽度计算任务结束')
            return
        self.result_viewers[1].GetRenderWindow().Finalize()
        super().closeEvent(event)


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    window = Window()
    window.show()
    sys.exit(app.exec())
