"""Continuous fixed-axis bull-nose cutter sweep along a straight segment."""
import math

import cadquery as cq
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.gp import gp_Vec


def projected_volume(tool, path, tool_volume):
    """Independent convex-body volume check, not used to build geometry."""
    from scipy.integrate import quad
    radius, corner = tool.radius, tool.corner
    flat_radius = radius - corner
    horizontal, drop = path.length, path.drop

    def rounded_contribution(phi):
        a = horizontal * math.cos(phi)
        b = -drop * math.sin(phi)
        if a <= 1e-14 or b >= a:
            angular = 2 * math.pi * b
        else:
            limit = math.acos(-b / a)
            angular = 2 * (a * math.sin(limit) + b * limit)
        return corner * (flat_radius + corner * math.cos(phi)) * angular

    transition = -math.atan2(horizontal, drop)
    rounded = quad(rounded_contribution, -math.pi / 2, 0,
                   points=[transition], epsabs=1e-8, epsrel=1e-10)[0]
    return (tool_volume + math.pi * flat_radius**2 * drop
            + 2 * radius * horizontal * (tool.height - corner) + rounded)


def build_bull_diagonal(tool, path, initial_tool, construction=None):
    # The rounded bottom equals a radius-r ball swept across a horizontal
    # disk of radius R-r; the cylindrical upper portion covers its top half.
    # Sweep the disk analytically, offset that solid by r, and join the exact
    # diagonal sweep of the upper cylinder. No tool-position sampling.
    from sweep_engine import Tool, make_tool, _exact_diagonal_polytool

    radius, corner = tool.radius, tool.corner
    if tool.height < 2 * corner:
        raise NotImplementedError('圆鼻刀高度小于两倍圆角半径，此斜向包络暂不支持。')
    if radius - corner <= 1e-8:
        raise NotImplementedError('圆鼻刀平底半径过小，此斜向包络暂不支持。')
    if path.drop == 0:
        raise ValueError('零下降量应使用水平扫掠。')
    try:
        wire = cq.Wire.makeCircle(radius - corner, cq.Vector(0, 0, corner), cq.Vector(0, 0, 1))
        disk = cq.Face.makeFromWires(wire)
        prism = BRepPrimAPI_MakePrism(disk.wrapped, gp_Vec(path.length, 0, -path.drop))
        if not prism.IsDone():
            raise RuntimeError('圆盘平移失败')
        disk_sweep = cq.Shape.cast(prism.Shape())
        offset = BRepOffsetAPI_MakeOffsetShape()
        offset.PerformByJoin(disk_sweep.wrapped, corner, 1e-7)
        if not offset.IsDone():
            raise RuntimeError('圆角偏置失败')
        rounded = cq.Shape.cast(offset.Shape())
        if not rounded.isValid() or len(rounded.Solids()) != 1:
            raise RuntimeError('圆角偏置体无效')
        upper_tool = Tool(kind='flat', radius=radius, height=tool.height - corner)
        upper, _ = _exact_diagonal_polytool(upper_tool, path, make_tool(upper_tool))
        upper = upper.translate((0, 0, corner))
        # Tangent offset surfaces cause a false disjoint result with OCCT's
        # default Boolean tolerance. Use a controlled fuzzy tolerance.
        result = upper.fuse(rounded, tol=1e-5)
        if not result.isValid() or len(result.Solids()) != 1:
            raise RuntimeError('圆角与刀身融合未得到单个有效实体')
        expected = projected_volume(tool, path, initial_tool.Volume())
        if abs(result.Volume() - expected) > max(1e-5, expected * 1e-6):
            raise RuntimeError('扫掠体积未通过独立几何校验')
        if construction is not None:
            construction.update(disk=disk, disk_sweep=disk_sweep,
                                rounded=rounded, shaft=upper)
        return result, 'analytic_diagonal_bull'
    except NotImplementedError:
        raise
    except Exception as exc:
        raise RuntimeError('圆鼻刀斜向解析扫掠失败（未使用采样替代）：%s' % exc) from exc
