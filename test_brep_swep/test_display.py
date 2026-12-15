import math
import pytest
from OCP.BRep import BRep_Tool

from run import brep_edges_actor, surface_actor
from sweep_engine import Path, Tool, build_sweep


def test_closed_brep_edges_are_closed_in_display():
    result = build_sweep(Tool(kind='bull'), Path(kind='arc', radius=8, angle_degrees=360))
    shape = result['shape']
    assert all(BRep_Tool.IsClosed_s(shell.wrapped) for shell in shape.Shells())
    surface_actor(shape, (.2, .4, .8), 1.)
    actor = brep_edges_actor(shape)
    poly = actor.GetMapper().GetInput()
    edges = [e for f in shape.Faces() for e in f.Edges()]
    assert poly.GetNumberOfLines() == len(edges)
    for index, edge in enumerate(edges):
        cell = poly.GetCell(index)
        start = poly.GetPoint(cell.GetPointId(0))
        end = poly.GetPoint(cell.GetPointId(cell.GetNumberOfPoints() - 1))
        if BRep_Tool.IsClosed_s(edge.wrapped):
            assert start == end


def test_bull_diagonal_construction_stages_are_actual_brep():
    path = Path(kind='diagonal', length=12, drop=3)
    result = build_sweep(Tool(kind='bull', radius=3, corner=.8, height=10), path)
    stages = result['construction']
    assert set(stages) == {'disk', 'disk_sweep', 'rounded', 'shaft'}
    assert stages['disk'].ShapeType() == 'Face'
    assert stages['disk'].Area() == pytest.approx(math.pi * 2.2**2)
    assert stages['disk_sweep'].isValid() and len(stages['disk_sweep'].Solids()) == 1
    assert stages['rounded'].isValid() and len(stages['rounded'].Solids()) == 1
    assert stages['rounded'].Volume() > stages['disk_sweep'].Volume()
    assert stages['shaft'].isValid()
