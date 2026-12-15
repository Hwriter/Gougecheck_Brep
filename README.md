# Gougecheck_Brep · BRep 过切检测

本项目用于复核 Siemens NX CAM 中已经生成的刀路。输入含已保存工序的 PRT，程序读取刀具和运动记录，构造刀具扫掠体，与设计工件求实体交集。发现重合体后，可回到对应工序、原始刀路行，查看交集体积和沿刀轴投影的最大嵌入宽度估算。

适合回答三个问题：哪条刀路进入了设计实体、重合部分在哪里、沿加工平面方向大约进入多宽。当前流程不生成新刀路，也不模拟每一步的剩余毛坯或判定漏切。

## 选择入口

以下 PowerShell 命令均从仓库根目录运行。各模块的 README 提供更多实验细节。

| 目的 | 命令 | 说明 |
| --- | --- | --- |
| 桌面端选工序检测 | `python.exe test_GGCheck/run.py` | [工艺树、双视图、本地结果](test_GGCheck/README.md) |
| 网页端全工序检测 | `python.exe GGCheck_web/app.py` | [上传 PRT、自动检测](GGCheck_web/README.md) |
| 核对原始刀路 | `python.exe test_path_class/run.py` | [运动分类与夹位配准](test_path_class/README.md) |
| 单独检查投影宽度 | `python.exe test_disCheck/run.py` | [读取已有桌面快照](test_disCheck/README.md) |
| 测试相切或微小穿透 | `python.exe test_brep_boom/run.py` | [内置几何场景](test_brep_boom/README.md) |
| 检查刀具扫掠几何 | `python.exe test_brep_swep/run.py` | [刀具参数、运动类型及 STEP 导出](test_brep_swep/README.md) |

[core](core/README.md) 记录可复用算法的组织原则。当前主流程仍跨目录引用以上模块，请保留仓库目录结构。

## 环境准备

开发环境为 Windows。下列版本来自一套现有环境，未限定最低版本。建议在独立的 Python 环境安装依赖。

```powershell
python.exe -m pip install cadquery numpy PySide6 vtk Flask pytest
python.exe -c "import cadquery, OCP, numpy, PySide6, vtk, flask"
```

本机版本为 CadQuery 2.8.0、NumPy 2.3.5、PySide6 6.11.0、VTK 9.6.2、Flask 3.1.2。网页后端也加载桌面检测模块，需要 Qt 和 VTK。前端 Three.js 随项目提供，见 [许可证](GGCheck_web/static/vendor/THREE-LICENSE)。

### 首次验证

没有 NX 时，可以先运行内置干涉和扫掠实验，或执行以下基础测试。

```powershell
python.exe -m pytest -q test_brep_boom/test_brep_cases.py test_disCheck/test_width_cache.py
```

这些测试覆盖典型几何关系和缓存行为。完整 PRT 导入还需要以下配置。

### 接入 NX 与外部解析脚本

1. 确认机器具备可运行的 NX CAM 环境和 STEP214 翻译器。将包含 `run_journal.exe` 的目录加入 PATH，使用 `Get-Command run_journal.exe` 检查实际路径。
2. 准备配套的 `simulation_server` 源码。当前仓库依赖其本地文件，单独克隆本仓库不能完成所有 PRT 读取和配准操作。
3. 按下表修改指向开发机的路径。路径以外部仿真服务目录为基准，需在启动程序前设置。

| 文件 | 常量 | 应指向 |
| --- | --- | --- |
| [run.py](test_path_class/run.py) | `NX_EXPORT` | `simulation_server/sim_server/nx_reader/nx_export.py` |
| [visual.py](test_path_class/visual.py) | `CLSF` | `simulation_server/sim_server/nx_reader/clsf.py` |
| [fixed_registration.py](test_path_class/fixed_registration.py) | `SERVER` | `simulation_server` 根目录 |

默认样例路径仅供开发机使用。工件、图纸、NC 文件和历史结果未随源码发布，请自行准备具有已保存 CAM 刀路的 PRT。

## 从导入到复核

### 桌面端

1. 选择 PRT，点击“读取并分类”。等工艺树出现、参考夹位的工件 BRep 预加载完成。
2. 核对工件与刀路位置，勾选工序或工艺组，点击“检测所选工序”。要测试整件，勾选根节点并核对工序总数。
3. 在结果表中先查看“未计算”，确认检测覆盖范围。再按工序、干涉状态和宽度筛选。
4. 选中结果，左侧对照工件、刀路和扫掠体，右侧检查重合体。需要排查局部异常时，切换到“二维投影”并开启“定位宽度”。
5. 重新打开同一模型后，程序尝试恢复最近一次保存的检测快照。若宽度算法已更新，点击“计算全部宽度”补算。最近一次仅检测部分工序时，恢复的快照也仅代表该次范围。

### 网页端

启动服务后打开 [本地检测页](http://127.0.0.1:5090/)，点击“导入 PRT 并检测”。上传请求上限为 500 MiB。任务依次执行，进度条按已完成工序和当前工序内的运动进度估算，各工序耗时差异较大。

- 同一服务进程可以复用相同文件已完成的结果。勾选“重新检测”可强制重算。
- “检测结果”和“工艺树”共享筛选条件。开启“显示筛选后全部重合体”后，点击右侧重合体可定位到对应记录。
- 左键旋转，中键平移，滚轮以鼠标位置缩放。二维模式下右侧仅平移和缩放，暂停双视图联动。
- 刷新或关闭页面会请求取消未完成任务。正在执行的 NX 导出或几何运算可能要等当前步骤结束才能响应。
- 默认只监听本机。服务未提供生产环境的身份认证和访问隔离，不建议直接开放到公网。

## 检测原理与结果解释

### 几何流程

1. NX 导出工序信息与 CLSF 运动记录。通过工序坐标系和配准矩阵将刀路变换到参考夹位，保留该夹位的多个工件实体。
2. 通过 NX STEP214 把 PRT 实体传入 OCCT。显示网格用于渲染，实体求交使用 BRep。导入与配准环节仍可能依赖外部脚本导出的 STL。
3. [engine.py](test_GGCheck/engine.py) 合并符合条件的连续共线运动，保留来源行。相同几何的扫掠体可复用，每个实际位置仍独立求交。原始运动数、检测结果行数和重合体数量可能不同。
4. 常规路径按刀具形状与运动类型构造扫掠体。平底、尖头、球头和圆鼻刀各自有适用范围，变刀轴、缺少刀具参数或不支持的组合可能无法计算。
5. 铣孔工序使用[原始轨迹投影包络](test_GGCheck/projection_envelope.py)，覆盖刀具运动高度范围。该简化会丢失平面位置与瞬时高度的对应关系，可能扩大交集。

| 状态或指标 | 复核要点 |
| --- | --- |
| 干涉 | 检出正体积实体交集。微小数值还需核对导出精度和几何容差 |
| 可能干涉 | 保守包络与工件相交，需要进一步核对真实三维运动 |
| 未发现正体积交集 | 当前算法未检出体积重叠，相切时最短距离也可能为零 |
| 未计算 | 本条未完成判定。检查刀具参数、运动类型、导出警告及几何运算错误 |
| 体积 mm³ | 本次扫掠与工件的交集体积。相邻扫掠可能重叠，逐行求和会重复计入 |
| 宽度未计算 | 可能已有重合体，但未取得可靠候选边界或尚未补算，不能按零处理 |

### 嵌入宽度 V3

桌面和网页共用 [analyze_width](test_GGCheck/run.py) 与 [投影及边界识别](test_disCheck/run.py)。以当前刀具轴为局部 Z 轴，将重合体的 BRep 可见轮廓投影至局部 XY 平面。对每个轮廓采样点，先求到候选工件边界的最近距离，再取这些距离的最大值。

- 平行刀轴的连通平面侧壁投影为有限线段，避免横孔把单个高度的截线切断。不同侧壁分别处理。平行刀轴的圆柱面仍使用有效高度截线。
- 红线为重合体投影，绿线为候选工件边界，蓝线为刀路，黄线为估算最大宽度的测量线。
- 宽度阈值默认 0，关闭宽度过滤。网页设置正阈值后仅显示宽度已知且大于阈值的记录。阈值控制显示，不改变布尔求交的容差。
- 该值描述横向嵌入，不能代表轴向切深。算法未遍历投影内部，边界归属仍依赖空间筛选。黄线斜连到远端点、跨越孔槽或宽度接近整段刀路长度时，应复核实际侧壁和刀具半径。

## 数据与维护

| 路径 | 用途 |
| --- | --- |
| `test_GGCheck/results/` | 桌面 SQLite 快照与宽度缓存。保存工件、重合体及重建所需信息，扫掠体按需重建 |
| `test_GGCheck/benchmark_runs/` | 批量测试的样本、报告和续测记录。删除会丢失相应历史和续测依据 |
| `GGCheck_web/uploads/` | 网页上传的 PRT 副本。服务重启会丢失内存任务和结果，上传文件可能仍保留 |

调整投影或宽度算法时，同步检查 [width_cache.py](test_disCheck/width_cache.py) 的 `ALGORITHM_VERSION`，避免旧值被当作新结果恢复。桌面快照与网页内存任务各自独立。

## 网页接口速查

接口定义见 [app.py](GGCheck_web/app.py)。以下路径均相对于本机服务。使用接口返回的任务 ID 和结果 ID，避免将工艺树序号或 CLSF 原始行号当成结果 ID。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/api/jobs` | multipart 上传字段 `file`，可选 `force=1` |
| GET | `/api/jobs/{id}` | 查询进度，完成后返回结果行和工艺树 |
| POST | `/api/jobs/{id}/cancel` | 请求取消 |
| GET | `/api/jobs/{id}/work` | 获取工件显示网格 |
| GET | `/api/jobs/{id}/results/{index}` | 获取单条刀路、扫掠体和重合体 |
| GET | `/api/jobs/{id}/results/{index}/projection` | 获取二维轮廓、候选边界和测量线 |
| POST | `/api/jobs/{id}/common-meshes` | JSON 字段 `ids` 指定结果 ID 数组，每批最多 50 条 |

## 常见问题

- **PRT 读取失败**：先确认 NX 可以打开该文件并读取已保存刀路，再检查外部脚本路径、NX 日志和 STEP214 安装。仅安装 Python 包无法替代 NX。
- **页面提示缺少投影接口**：执行 `Get-NetTCPConnection -LocalPort 5090 -State Listen` 核对监听进程。确认当前任务已经结束后再切换服务版本，刷新浏览器加载对应前端。
- **没有显示重合体**：清空工序搜索，将阈值设为 0，切换到全部结果，检查是否存在未计算记录或当前选择的工序没有交集。
