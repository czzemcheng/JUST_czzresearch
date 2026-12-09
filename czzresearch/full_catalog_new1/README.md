# JUST 新星表全范围导星统计 · 中央星 v1

本程序给 v1 表的每一颗中央星放置 A、B、C、D 四台导星相机，在新版导星表中计数，再为初始存在空相机的视场寻找可行焦面旋转角。正式分析覆盖输入表已有的天区，不再施加上次的局部银经、银纬窗口。程序按表中的行计数，直接使用老师给的候选表，不另外施加星等、近邻或优先级筛选。

本地复算的更新版汇报在 [汇报 Markdown](汇报/JUST全量导星分析汇报.md) 和 [汇报 PDF](汇报/JUST全量导星分析汇报.pdf)。 [全量结果总表](results/full_spherical_v2/report/overall_summary.csv) 与 [作业清单](results/full_spherical_v2/manifest.json) 对应球面求解器 `spherical_intervals_v2`。东方提交用的压缩包在 [东方提交](东方提交/)。

## 1. 上传哪些文件

已有“东方”项目时，把本目录的 `code/` 上传覆盖服务器项目的同名目录。服务器项目可以沿用原目录名，提交时进入实际项目目录。现有 `jobs/analyze.slurm`、Python 环境和两张 FITS 可以继续使用。首次部署时上传 `code/`、`jobs/` 和 `requirements.txt`。如果组内已有星表共享副本，提交时指定目录即可。

| 文件名 | 用途 | 本次提供的表头行数 |
| --- | --- | ---: |
| `gaia3_cstar_gmag13_30arcsec_v1.fits` | 每行一个中央星视场 | 1,227,509 |
| `gaia3_gstar_14gmag19_skycut.fits` | 所有视场共用的导星候选 | 43,973,844 |

代码目录和数据目录可以像下面这样并排放置。这样程序能自动找到星表，提交命令可省略 `--data-dir`。

```text
项目目录/
├── selection of star/         两张 FITS
└── full_catalog_new1/
    ├── README.md
    ├── requirements.txt
    ├── jobs/analyze.slurm     东方批处理作业
    └── code/                  Python 入口、相机计数、旋转搜索和汇总绘图
```

## 2. 准备 Python 环境

通过“东方”的登录方式进入登录节点，切换到上传的 `full_catalog_new1` 目录。程序面向 Linux、Python 3.10 或更高版本。已有课题组 Python 环境时，先激活该环境，再在**同一终端**执行下面两行。第二行记录解释器的绝对路径，供计算节点使用，该路径须位于共享存储。

```bash
python --version
export PYTHON_BIN="$(command -v python)"
```

依赖是 NumPy、SciPy、Astropy、pandas 和 Matplotlib，最低版本见 `requirements.txt`。如果组内环境尚缺依赖，可以在项目目录用符合版本要求的 Python 建独立环境，使用平台允许的镜像或组内离线软件包安装。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHON_BIN="$(command -v python)"
```

## 3. 先提交一个小样本，再提交全表

下面的命令在 **`full_catalog_new1` 目录**执行。把第一行引号里的示意路径改成两张 FITS 在服务器上的实际目录。手册列出的正式账号调试分区为 `debug`，正式计算分区为 `normal`。如果是试用账号，按账号实际权限改用对应分区，手册中试用分区示例为 `test`。

```bash
DATA_DIR="/请替换为两张FITS所在的目录"
sbatch -p debug -t 01:00:00 jobs/analyze.slurm --data-dir "$DATA_DIR" --limit 200 --chunk-size 50 --output results/first-200_spherical_v2
```

小样本只取 v1 的前 200 行中央星，导星仍读整张表，所以这次试跑也能检查建索引时的内存需求。查看返回的作业号，用自己的作业号替换下面的 `123456`。

```bash
squeue -j 123456
tail -n 30 just-v1-123456.log
sacct -j 123456 --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

小样本跑完后，打开 `results/first-200_spherical_v2/report/overall_summary.csv`，确认 `n_center_stars` 等于 200，且 `n_solved + n_unsolved = n_initially_blind`。正式提交用下列命令。新版输出目录独立于原有的 `results/full/`，便于核对两批结果。

```bash
sbatch -p normal jobs/analyze.slurm --data-dir "$DATA_DIR" --output results/full_spherical_v2
```

模板申请单节点、4 个 CPU 核、12 GB 内存、8 小时。这是起始配置，实际峰值内存和耗时请以首次上机日志为准。调整资源时可以给 `sbatch` 加 `-t`、`--mem` 或 `--cpus-per-task`，程序会按所申请的 CPU 数并行处理不同的中央星块，进程共用一棵导星空间索引。

## 4. 在哪里看结果

按上述命令，全量结果在 `results/full_spherical_v2/`，试跑结果在 `results/first-200_spherical_v2/`。程序在所有中央星处理完、汇总与角度验证通过后发布 `report/`。

| 路径 | 内容 |
| --- | --- |
| `manifest.json` | 两张输入表的行数、文件名、SHA-256，分析代码指纹、软件版本、样本范围及求解器标识 `spherical_intervals_v2` |
| `parts/centers_*.csv` | 每颗中央星一行，保留原 FITS 行号（从 0 开始）、Gaia 源编号、坐标、四台相机初始计数及旋转结果 |
| `report/overall_summary.csv` | 全文汇报用的总数、各相机均值与空相机率、初始盲视场比例、解决率、正负转角数、绝对转角 P50/P90/P99 |
| `report/guide_camera_latitude_bins.csv` | 各银纬段的中央星数、平均导星数、各台相机为空和至少一台为空的比例 |
| `report/focal_rotation_all_blind.csv` | 所有初始盲视场的逐星明细，包括附近导星数、有无解及旋转后各相机的计数 |
| `report/rotation_latitude_bins.csv`、`report/rotation_by_initial_blind_count.csv` | 按银纬、按初始空相机台数（1 至 4 台）的解决率 |
| `report/rotation_cumulative.csv` | 在给定绝对转角以内能解决的视场数，以及相对已解决视场和全部初始盲视场的两种累计百分比 |
| `report/rotation_histogram.csv` | 按 2° 区间统计的绝对转角直方图数据 |
| `report/guide_camera_latitude_analysis.png`、`report/focal_rotation_all_blind_summary.png` | 银纬导星统计图与旋转统计图 |
| `report/focal_rotation_example.png` | 按中央星表顺序取第一个成功解决的例子，画出旋转前后四台相机的位置与计数。有成功案例时生成 |

**最常用的两个百分数**分别是 `prob_any_camera_empty_pct`（至少一台初始为空的视场数 ÷ 全部中央星视场数 × 100）和 `solved_among_initially_blind_pct`（旋转后四台都有导星的视场数 ÷ 初始盲视场数 × 100）。转角分位数仅统计成功解决的视场。汇总表中分母为 0 的百分比留空。逐星表中 `solved` 留空表示初始四台已有导星，0 表示初始盲且搜索未找到解，1 表示找到并复核了解。用 Excel 打开明细时，将 `source_id` 列按文本导入，以保留 Gaia 编号的全部数字。

## 5. 与上次的计算口径

- 沿用 317.5 mm 相机偏心距、36 mm 探测器尺寸、0.128 mm/角秒的板尺度。与旧代码相同，相机视场按半径约 2.34 角分的圆计算，初始方位角依次为 0°、90°、180°、270°，自北向东计角。
- 初始 A–D 台中任一台导星数为零，就将该中央星记为一个初始盲视场。导星取自整张 `skycut` 表，边缘视场只统计表内已有的候选。
- 正式入口调用 `rotation.py` 的球面区间求解器。每颗候选星给出一段可进入相机的转角区间，先对同一台相机取并集，再求四台相机的交集。程序在严格满足 `|转角| < 44.9°` 的交集中从小绝对转角开始选择，并用同一导星索引复核四台计数。对于落在区间端点上的解，向区间内部移至多 `10⁻⁸°`，减轻不同坐标计算在相机边缘的舍入差异。旧方法保留在 `legacy_rotation.py` 供复查历史结果。
- 上次两张图用了两套相差 1° 的银纬分箱。相机计数保留 21–26°、26–31° 等原边界，旋转统计保留 20–25°、25–30° 等原边界，并各自延伸至南北两极。区间左闭右开，最后一箱含 +90°。相机计数两极处的箱宽按极点截断。

## 6. 作业中断后如何继续

用相同星表、代码、软件环境和分块大小，向同一个输出目录再次提交原命令即可。已完整写入的分块会跳过，未完成的块会重算。可以调整 CPU 数和作业时限。若要更改输入或分析配置，使用 `--output 新的结果目录` 保留独立记录。登录节点仅用于准备环境、提交作业和查看结果。
