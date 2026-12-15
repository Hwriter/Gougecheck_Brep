from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals

def actor_for(shape, color, opacity):
    vertices, triangles = shape.tessellate(0.03)
    pts=vtkPoints(); cells=vtkCellArray()
    for p in vertices: pts.InsertNextPoint(p.x,p.y,p.z)
    for tri in triangles:
        cells.InsertNextCell(3)
        for i in tri: cells.InsertCellPoint(i)
    poly=vtkPolyData(); poly.SetPoints(pts); poly.SetPolys(cells)
    normals=vtkPolyDataNormals(); normals.SetInputData(poly); normals.SetFeatureAngle(30.0); normals.SplittingOn(); normals.ConsistencyOn(); normals.AutoOrientNormalsOn(); normals.ComputePointNormalsOn()
    mapper=vtkPolyDataMapper(); mapper.SetInputConnection(normals.GetOutputPort())
    actor=vtkActor(); actor.SetMapper(mapper); actor.GetProperty().SetColor(*color); actor.GetProperty().SetOpacity(opacity); actor.GetProperty().SetInterpolationToPhong()
    return actor


def line_actor_for(points, color=(1.0, 0.12, 0.08), width=5.0):
    pts=vtkPoints(); cells=vtkCellArray()
    cells.InsertNextCell(len(points))
    for point in points: cells.InsertCellPoint(pts.InsertNextPoint(*map(float,point)))
    poly=vtkPolyData(); poly.SetPoints(pts); poly.SetLines(cells)
    mapper=vtkPolyDataMapper(); mapper.SetInputData(poly)
    actor=vtkActor(); actor.SetMapper(mapper); actor.GetProperty().SetColor(*color); actor.GetProperty().SetLineWidth(width); actor.GetProperty().SetLighting(False); actor.PickableOff()
    return actor


def common_actor_for(rows, indices=None):
    """One render actor with a result index for each tessellated cell."""
    pts = vtkPoints(); cells = vtkCellArray(); cell_rows = []
    for index, row in enumerate(rows):
        if indices is not None and index not in indices:
            continue
        shape = row.get('common')
        if shape is None:
            continue
        vertices, triangles = shape.tessellate(0.03)
        offset = pts.GetNumberOfPoints()
        for point in vertices:
            pts.InsertNextPoint(point.x, point.y, point.z)
        for tri in triangles:
            cells.InsertNextCell(3)
            for vertex in tri:
                cells.InsertCellPoint(offset+vertex)
            cell_rows.append(index)
    poly = vtkPolyData(); poly.SetPoints(pts); poly.SetPolys(cells)
    mapper = vtkPolyDataMapper(); mapper.SetInputData(poly)
    actor = vtkActor(); actor.SetMapper(mapper)
    actor.GetProperty().SetColor(.9, .1, .1)
    return actor, cell_rows

