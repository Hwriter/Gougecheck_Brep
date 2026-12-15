"""Present only cutter information explicitly exported from the PRT."""


def describe_tool(operation):
    if not operation:
        return '刀具：选择具体工序', '请选择工艺树中的具体工序。'
    data = operation.get('tool_dimensions') or {}
    name = operation.get('tool_name') or '未提供名称'
    kind = data.get('cutter_type')
    label = {1: '铣刀', 2: '钻头'}.get(kind, '类型未确认')
    diameter = data.get('diameter')
    size = ('  φ%g mm' % diameter) if isinstance(diameter, (int, float)) else ''
    summary = '刀具：%s%s' % (label, size)
    rows = [('工序', operation.get('name') or '未知'), ('刀具名称', name), ('刀具类别', label),
            ('NX 类型 / 子类型', '%s / %s' % (kind if kind is not None else '未知', data.get('cutter_subtype', '未知')))]
    for key, title, unit in [('diameter', '直径', 'mm'), ('length', '刀具全长', 'mm'),
                             ('flute_length', '刃长', 'mm'), ('lower_radius', '底部圆角半径', 'mm'),
                             ('taper_angle', '刀身锥角', '°'), ('tip_angle', '刀尖角参数', '°'),
                             ('point_angle', '钻尖顶角', '°')]:
        value = data.get(key)
        if isinstance(value, (int, float)):
            rows.append((title, '%g %s' % (value, unit)))
    if not data:
        rows.append(('参数', 'PRT 未提供刀具参数'))
    return summary, '\n'.join('%s：%s' % row for row in rows)
