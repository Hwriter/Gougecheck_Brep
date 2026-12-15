"""Prepare an isolated NX CLSF template that preserves more output digits."""
import os
import re
import shutil
from pathlib import Path


def prepare_precision_env(journal_exe, temp_dir):
    root = Path(journal_exe).resolve().parent.parent
    original = root / 'MACH' / 'resource' / 'tool_path'
    if not (original / 'clsf.tcl').is_file() or not (original / 'clsf.def').is_file():
        raise FileNotFoundError('找不到 NX 标准刀路导出模板：' + str(original))
    target = Path(temp_dir) / 'precision_tool_path'
    shutil.copytree(original, target)
    tcl = target / 'clsf.tcl'
    content = tcl.read_text(encoding='latin1')
    marker = '  if {[info exists mom_clsf_decimal_places]} {'
    if content.count(marker) != 1:
        raise RuntimeError('无法识别 NX CLSF 数字格式设置')
    content = content.replace(marker, '  set mom_clsf_decimal_places 12\n' + marker, 1)
    pattern = r'  set format f\s+set local_val \[format "%10\.\$mom_clsf_decimal_places\$format" \$mom_mcs_goto\(0\)\].*?(?=  set xyz_text \[MOM_do_template xyz CREATE\])'
    content, count = re.subn(pattern, '', content, count=1, flags=re.DOTALL)
    if count != 1:
        raise RuntimeError('无法识别 NX CLSF 刀位长度限制')
    tcl.write_text(content, encoding='latin1', newline='\n')
    definition = target / 'clsf.def'
    data = definition.read_text(encoding='latin1')
    for name in ('Real', 'Real_x', 'Real_y', 'Real_z'):
        data, count = re.subn(r'(?m)^(FORMAT\s+' + name + r'\s+)"%[-.]?\.4f"', r'\1"%-.12f"', data)
        if count != 1:
            raise RuntimeError('无法识别 NX CLSF 格式：' + name)
    definition.write_text(data, encoding='latin1', newline='\n')
    env = os.environ.copy()
    env['UGII_CAM_TOOL_PATH_DIR'] = str(target) + os.sep
    return env
