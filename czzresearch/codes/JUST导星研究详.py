#!/usr/bin/env python
# coding: utf-8

# In[1]:


from pathlib import Path
from astropy.table import Table

# 数据文件和 notebook 放在同一个文件夹；如果从别处启动，也能自动往上一级找
DATA_DIR = Path.cwd()
if not (DATA_DIR / "GaiaReduce_dr3_cstar.fits").exists():
    DATA_DIR = DATA_DIR.parent

cstar_file = DATA_DIR / "GaiaReduce_dr3_cstar.fits"
data_c = Table.read(cstar_file, hdu=1)

print("数据目录：", DATA_DIR)
print("\n=== 中央星文件的列名 ===")
print(data_c.colnames)
print("\n=== 中央星文件前10行数据 ===")
print(data_c[:10])


# In[2]:


from astropy.table import Table

gstar_file = DATA_DIR / "GaiaReduce_dr3_gstar_magcut18.0_0ra180.fits"
data_g = Table.read(gstar_file, hdu=1)

print("=== 导星文件的列名 ===")
print(data_g.colnames)
print("\n=== 导星文件前5行数据 ===")
print(data_g[:5])


# In[3]:


import matplotlib.pyplot as plt
from astropy.table import Table

data_c = Table.read(DATA_DIR / "GaiaReduce_dr3_cstar.fits", hdu=1)

plt.figure(figsize=(8, 8))
plt.scatter(data_c["ra"], data_c["dec"], s=0.06, alpha=0.5)
plt.xlabel("RA (deg)")
plt.ylabel("Dec (deg)")
plt.title("Center Star Distribution (cstar, mag < 13)")
plt.grid()
plt.show()

print(f"中央星总数：{len(data_c)} 颗")


# In[4]:


import matplotlib.pyplot as plt
from astropy.table import Table

data_g = Table.read(
    DATA_DIR / "GaiaReduce_dr3_gstar_magcut18.0_0ra180.fits",
    hdu=1,
)

plt.figure(figsize=(8, 8))
plt.scatter(data_g["ra"], data_g["dec"], s=0.1, alpha=0.3)
plt.xlabel("RA (deg)")
plt.ylabel("Dec (deg)")
plt.title("Guide Star Distribution (gstar, 13 < mag < 18)")
plt.grid()
plt.show()

print(f"左半天导星总数：{len(data_g)} 颗")


# In[5]:


from astropy.table import Table

# 先用一个小天区检查相机视场和计数流程
data_c = Table.read(DATA_DIR / "GaiaReduce_dr3_cstar.fits", hdu=1)
test_area = data_c[
    (data_c["ra"] > 150)
    & (data_c["ra"] < 151)
    & (data_c["dec"] > 0)
    & (data_c["dec"] < 1)
]

print(f"RA 150~151, Dec 0~1 里共有 {len(test_area)} 颗中央星。")
test_area.sort("phot_g_mean_mag")
if len(test_area) > 0:
    first_star = test_area[0]
    print(
        "最亮的一颗星："
        f"RA={first_star['ra']:.4f}, "
        f"Dec={first_star['dec']:.4f}, "
        f"G={first_star['phot_g_mean_mag']:.2f}"
    )


# In[6]:


import sys

# 路径写到包含 JUST_fiberassign 这个文件夹的那一层！
# 比如你的路径是 C:\Users\czzem\...\JUST_fiberassign-main\JUST_fiberassign
# 那你填到 JUST_fiberassign-main 这一层即可
project_root = r"C:\Users\czzem\Desktop\JUST_project\JUST_fiberassign-main"

if project_root not in sys.path:
    sys.path.append(project_root)

# 现在像正常包一样导入
from JUST_fiberassign.utils import xy2radec, get_radius_deg

print("成功以标准包的方式导入了老师的函数！")
#希望是把函数成功调来了


# In[7]:


import astropy.units as u
from astropy.coordinates import SkyCoord

# 老师指定的简化参数
CAMERA_RADIUS_MM = 317.5
DETECTOR_SIZE_MM = 36.0
PLATE_SCALE_MM_PER_ARCSEC = 128e-3

# 毫米 -> 角秒 -> 度
CAMERA_OFFSET_DEG = (
    CAMERA_RADIUS_MM / PLATE_SCALE_MM_PER_ARCSEC / 3600.0
)
FOV_RADIUS_DEG = (
    DETECTOR_SIZE_MM / 2.0 / PLATE_SCALE_MM_PER_ARCSEC / 3600.0
)

print(f"相机中心角距离 = {CAMERA_OFFSET_DEG:.6f} 度")
print(f"视场半径 = {FOV_RADIUS_DEG:.6f} 度")


def offset_coord(ra_deg, dec_deg, position_angle_deg):
    """从天球上的中心点出发，沿指定方位角移动相机中心角距离。"""
    center = SkyCoord(
        ra=ra_deg * u.deg,
        dec=dec_deg * u.deg,
        frame="icrs",
    )
    return center.directional_offset_by(
        position_angle_deg * u.deg,
        CAMERA_OFFSET_DEG * u.deg,
    )


# In[8]:


# 先用一颗中央星检查四个相机的位置
center_ra = float(test_area[0]["ra"])
center_dec = float(test_area[0]["dec"])

camera_offsets_deg = [
    ("Camera A", 0.0),
    ("Camera B", 90.0),
    ("Camera C", 180.0),
    ("Camera D", 270.0),
]

print(f"中央星: RA={center_ra:.4f}, Dec={center_dec:.4f}")
for name, position_angle in camera_offsets_deg:
    camera = offset_coord(center_ra, center_dec, position_angle)
    print(
        f"{name} ({position_angle:.0f} 度) -> "
        f"RA={camera.ra.deg:.4f}, Dec={camera.dec.deg:.4f}"
    )


# In[9]:


from astropy.coordinates import SkyCoord
import astropy.units as u
import numpy as np
import JUST_fiberassign.utils as utils

# 中央星坐标（你选的那颗最亮的）
center_ra = test_area[0]['ra']
center_dec = test_area[0]['dec']
print(f"中央星坐标: RA={center_ra:.4f}, DEC={center_dec:.4f}\n")

# 截取中央星附近 2 度的导星
gstar_nearby = data_g[(data_g['ra'] > center_ra - 2) & (data_g['ra'] < center_ra + 2) &
                      (data_g['dec'] > center_dec - 2) & (data_g['dec'] < center_dec + 2)]
print(f"附近 2 度范围内的导星总数: {len(gstar_nearby)} 颗")

# ✅ 修复单位问题：用 .value 取纯数字，再手动乘单位，就不会出现 deg² 的报错
gstar_coords = SkyCoord(ra=gstar_nearby['ra'].value * u.deg, 
                        dec=gstar_nearby['dec'].value * u.deg)
print("✅ 导星 SkyCoord 对象构建成功！")


# In[10]:


camera_coords = []
for name, position_angle in camera_offsets_deg:
    camera = offset_coord(center_ra, center_dec, position_angle)
    camera_coords.append((name, camera.ra.deg, camera.dec.deg))
    print(
        f"{name} -> RA={camera.ra.deg:.4f}, "
        f"Dec={camera.dec.deg:.4f}"
    )


# In[11]:


from astropy.coordinates import SkyCoord
import astropy.units as u
import numpy as np

# 导星数据（附近2度内），修复单位
gstar_nearby = data_g[(data_g['ra'] > center_ra - 2) & (data_g['ra'] < center_ra + 2) &
                      (data_g['dec'] > center_dec - 2) & (data_g['dec'] < center_dec + 2)]
gstar_coords = SkyCoord(ra=gstar_nearby['ra'].value * u.deg,
                        dec=gstar_nearby['dec'].value * u.deg)

fov_radius = 4.7 / 60 / 2   # 视场半径（度）
print(f"视场半径 = {fov_radius:.4f} 度\n")

has_star_flags = []
counts = []

print("--- 逐个检查相机 ---")
for name, cam_ra, cam_dec in camera_coords:
    cam_coord = SkyCoord(ra=cam_ra * u.deg, dec=cam_dec * u.deg)
    sep = cam_coord.separation(gstar_coords).deg
    count = int(np.sum(sep < fov_radius))
    has_star = count >0
    has_star_flags.append(has_star)
    counts.append(count)
    status = "有导星" if has_star else "❌ 无导星"
    print(f"{status}  {name}: {count} 颗")

# 总结
print("\n--- 总结 ---")
missing = [name for (name, _, _), flag in zip(camera_coords, has_star_flags) if not flag]
if not missing:
    print("四个相机全部都有导星！")
else:
    print(f"以下相机没有导星: {missing}")
print(f"导星总数: {sum(counts)} 颗")


# In[12]:


import matplotlib.pyplot as plt
from matplotlib.patches import Circle

plt.figure(figsize=(10, 10))

# 1. 画导星（蓝点）
plt.scatter(gstar_nearby['ra'], gstar_nearby['dec'],
            s=4, alpha=0.6, label='Guide Stars')

# 2. 画中央星（黄星）
plt.scatter(center_ra, center_dec, color='gold', marker='*', s=300,
            edgecolors='black', linewidths=1.5, label='Center Star', zorder=5)

# 3. 画四个相机和视场圈
for i, (name, cam_ra, cam_dec) in enumerate(camera_coords):
    # 相机中心
    plt.scatter(cam_ra, cam_dec, color='red', marker='x', s=80,
                linewidths=2, label='Cameras' if i == 0 else "", zorder=4)
    # 视场圈
    circle = Circle((cam_ra, cam_dec), fov_radius, color='red',
                    fill=False, linewidth=1.5, alpha=0.9)
    plt.gca().add_patch(circle)
    # 标注名字
    plt.annotate(name, (cam_ra, cam_dec), textcoords="offset points",
                 xytext=(12, 12), fontsize=10, color='red', fontweight='bold')

# 4. 锁定比例
plt.gca().set_aspect('equal', adjustable='box')

plt.xlabel('RA (deg)')
plt.ylabel('DEC (deg)')
plt.title(f'Center Star & 4 Camera FOVs\nCenter: RA={center_ra:.3f}, DEC={center_dec:.3f}')
plt.legend(loc='upper right')
plt.grid()
plt.show()
#太好了画出来了，我们选定的天区中以最亮的中央星为中心，检查了四个导星相机里是否有导星以及有多少颗并画出了示意图。


# In[13]:


from astropy.coordinates import SkyCoord
import astropy.units as u

# 一次性把 test_area 周围 3 度范围内的导星全部取出来，涵盖所有相机可能落点
gstar_coords_all = SkyCoord(
    ra=data_g[(data_g['ra'] > 148) & (data_g['ra'] < 153) & 
              (data_g['dec'] > -2) & (data_g['dec'] < 3)]['ra'].value * u.deg,
    dec=data_g[(data_g['ra'] > 148) & (data_g['ra'] < 153) & 
               (data_g['dec'] > -2) & (data_g['dec'] < 3)]['dec'].value * u.deg
)
print(f"全局导星数据准备完毕，共 {len(gstar_coords_all)} 颗导星。")


# In[14]:


from astropy.coordinates import SkyCoord
import astropy.units as u
import numpy as np
from astropy.table import Table

# 小天区示例：统计每颗中央星的四台相机各有多少颗导星
mask = (
    (data_g["ra"] > 148)
    & (data_g["ra"] < 153)
    & (data_g["dec"] > -2)
    & (data_g["dec"] < 3)
)
gstar_coords_all = SkyCoord(
    ra=data_g[mask]["ra"].value * u.deg,
    dec=data_g[mask]["dec"].value * u.deg,
)

results = []
for i in range(len(test_area)):
    target_ra = float(test_area[i]["ra"])
    target_dec = float(test_area[i]["dec"])
    counts = []
    for _, position_angle in camera_offsets_deg:
        camera = offset_coord(target_ra, target_dec, position_angle)
        separation = camera.separation(gstar_coords_all).deg
        counts.append(int(np.sum(separation < FOV_RADIUS_DEG)))

    results.append(
        {
            "序号": i,
            "RA": round(target_ra, 4),
            "Dec": round(target_dec, 4),
            "G": round(float(test_area[i]["phot_g_mean_mag"]), 2),
            "Cam_A": counts[0],
            "Cam_B": counts[1],
            "Cam_C": counts[2],
            "Cam_D": counts[3],
            "总计": sum(counts),
            "有盲相机": "是" if 0 in counts else "否",
        }
    )

camera_report = Table(rows=results)
camera_report.write("camera_report.csv", format="csv", overwrite=True)
camera_report.to_pandas()


# In[15]:


# 检查靠近导星表覆盖边缘的小天区
edge_area = data_c[
    (data_c["ra"] > 101)
    & (data_c["ra"] < 104)
    & (data_c["dec"] > 39)
    & (data_c["dec"] < 42)
]
print(f"边缘测试天区里有 {len(edge_area)} 颗中央星。")

edge_guide_mask = (
    (data_g["ra"] > 99)
    & (data_g["ra"] < 104)
    & (data_g["dec"] > 38)
    & (data_g["dec"] < 43)
)
edge_guide_coords = SkyCoord(
    ra=data_g[edge_guide_mask]["ra"].value * u.deg,
    dec=data_g[edge_guide_mask]["dec"].value * u.deg,
)

edge_results = []
for i in range(len(edge_area)):
    target_ra = float(edge_area[i]["ra"])
    target_dec = float(edge_area[i]["dec"])
    counts = []
    for _, position_angle in camera_offsets_deg:
        camera = offset_coord(target_ra, target_dec, position_angle)
        counts.append(
            int(np.sum(camera.separation(edge_guide_coords).deg < FOV_RADIUS_DEG))
        )

    edge_results.append(
        {
            "序号": i,
            "RA": round(target_ra, 4),
            "Dec": round(target_dec, 4),
            "Cam_A": counts[0],
            "Cam_B": counts[1],
            "Cam_C": counts[2],
            "Cam_D": counts[3],
            "有盲相机": "是" if 0 in counts else "否",
        }
    )

Table(rows=edge_results).to_pandas()


# ## 10. 全天导星随银纬的变化
# 
# 老师的处理要求：
# 
# 1. 把赤道坐标 `(RA, Dec)` 转成银河坐标 `(l, b)`，中央星和导星采用相同筛选：
#    `b > 21°`、`2° < l < 50°`。
# 2. 按中央星的银纬 `b` 每 5° 分箱，统计每台导星相机里的平均导星数。
# 3. 相机中心距焦面中心 `317.5 mm`，靶面边长 `36 mm`，
#    简化比例尺为 `128 μm/arcsec`。
# 4. 检查“至少一台相机里没有导星”的概率。
# 
# 下面把重复的大数据读取、空间索引和分箱统计放进
# `guide_camera_analysis.py`，notebook 只保留最终分析流程。
# 

# In[16]:


from IPython.display import display
import guide_camera_analysis as gca

# 两个导星文件一共约 1.73 亿行。脚本按 500 万行分块读取，
# 只保留满足银河坐标条件的导星，避免一次性复制整张全天表。
guide_xyz = gca.load_selected_guide_stars()
center_stars = gca.load_selected_center_stars()

# 所有导星只建一次 KD-tree；四台相机共享这个空间索引。
# 对每个中央星，沿四个方位角移动 CAMERA_OFFSET_DEG 得到四台相机中心。
camera_counts = gca.count_guide_stars_per_camera(
    guide_xyz,
    center_stars,
)

# 每行是一颗中央星，四列分别是 A/B/C/D 相机的导星数。
# 某一行为 0 表示该相机没有导星。
summary = gca.summarize_by_latitude(center_stars, camera_counts)
overall_any_empty_pct = (
    100.0 * (camera_counts == 0).any(axis=1).mean()
)

print(
    "全样本中，至少一台相机无导星的概率："
    f"{overall_any_empty_pct:.2f}%"
)
display(summary.round(2))


# In[17]:


from IPython.display import Image, display

csv_path = gca.BASE_DIR / "guide_camera_latitude_bins.csv"
png_path = gca.BASE_DIR / "guide_camera_latitude_analysis.png"

summary.to_csv(csv_path, index=False, encoding="utf-8")
gca.make_plot(summary, png_path)

print("统计表：", csv_path)
print("图：", png_path)

# 上半图：四台相机的平均导星数。
# 下半图：各相机无导星概率，以及“至少一台相机无导星”的总概率。
display(Image(filename=str(png_path)))


# ## 11. 任务二：焦平面旋转，怎样想最简单
# 
# 把四台相机想成安装在同一个圆盘上的四个探照灯：
# 
# - 圆盘中心是中央星；
# - 四个灯距离中心都是 `317.5 mm`；
# - 四个灯彼此相差 90°；
# - 每个灯有一个半径约 `2.34 角分` 的圆形视场；
# - 任务是转动圆盘，让四个灯下面都至少有一颗导星。
# 
# ### 第一层：最容易理解的网格法
# 
# 令旋转角为 `phi`。四台相机的位置角就是：
# 
# ```text
# phi, phi+90°, phi+180°, phi+270°
# ```
# 
# 先从 `-44.9°` 到 `44.9°` 每隔 `0.05°` 试一次。每个角度都数四台相机的导星，
# 只有四个数都大于 0 才合格；最后选离 0° 最近的合格角度。
# 
# ### 第二层：为什么能算得更快
# 
# 对一颗导星，可以反推出“相机转到哪些角度时能看见它”。这些角度组成一个区间。
# 把所有导星给出的区间合并，就得到第一台相机的全部可见方向；另外三台相机只需把
# 这个方向分别平移 `90°`、`180°`、`270°`，再求四个集合的交集。
# 
# 若导星到中央星的角距离为 `d`，相机中心半径为 `R`，视场半径为 `f`，
# 区间半宽为：
# 
# ```text
# Delta = arccos[(d² + R² - f²) / (2dR)]
# ```
# 
# 这相当于把“不断试角度”换成“直接算出哪些角度可行”。
# 区间计算使用小角度平面近似，选到候选角后仍会用原来的球面角距离代码复核，
# 所以最终四台相机计数不会只依赖近似公式。
# 
# 如果四个区间的交集为空，或者可行角全部在 `(-45°, 45°)` 之外，就说明这颗中央星
# 无法通过允许范围内的旋转解决。
# 

# In[3]:


import numpy as np
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree
import astropy.units as u
import focal_rotation_search as frs

# 用真实数据中一个“初始有一台盲相机”的例子
example_index = 20
center_ra = float(center_stars["ra"][example_index])
center_dec = float(center_stars["dec"][example_index])
center = SkyCoord(ra=center_ra*u.deg, dec=center_dec*u.deg, frame="icrs")

# 候选角度。+90 度和原方向重复，所以搜索区间取 (-45, 45)
trial_angles = np.arange(-44.9, 44.95, 0.05)

# 全天导星只建立一次空间索引
global_tree = cKDTree(guide_xyz)

# 旋转零度时，先检查任务一的结果
initial_counts = frs.count_at_rotations(
    center,
    global_tree,
    np.array([0.0]),
)[0]

# 只保留可能进入四台相机视场的导星，减小搜索规模
local_tree, nearby_count = frs.local_guide_tree(
    global_tree,
    guide_xyz,
    center_ra,
    center_dec,
)

# 对全部候选旋转角，一次性计算四台相机的导星数
trial_counts = frs.count_at_rotations(
    center,
    local_tree,
    trial_angles,
)

# 四列都大于零，才是四台相机都有导星
feasible = (trial_counts > 0).all(axis=1)
feasible_indices = np.flatnonzero(feasible)

if len(feasible_indices) > 0:
    best_index = feasible_indices[
        np.argmin(np.abs(trial_angles[feasible_indices]))
    ]
    solution = frs.RotationSolution(
        center_index=example_index,
        center_ra_deg=center_ra,
        center_dec_deg=center_dec,
        center_l_deg=float(center_stars["l"][example_index]),
        center_b_deg=float(center_stars["b"][example_index]),
        initial_counts=tuple(initial_counts),
        rotation_deg=float(trial_angles[best_index]),
        rotated_counts=tuple(trial_counts[best_index]),
        guide_count_nearby=nearby_count,
    )
    frs.print_solution(solution)
else:
    solution = None
    print("在 (-45°, 45°) 内没有找到满足条件的旋转角。")


# In[4]:


from IPython.display import Image, display

if solution is not None:
    rotation_plot_path = (
        gca.BASE_DIR / "focal_rotation_example.png"
    )
    frs.plot_rotation_solution(
        solution,
        guide_xyz,
        rotation_plot_path,
    )
    print("旋转前后对照图：", rotation_plot_path)
    display(Image(filename=str(rotation_plot_path)))
else:
    print("没有可行旋转角，因此不绘图。")


# ### 单颗中央星的结果
# 
# 例子中中央星序号为 `20`。初始相机计数是 `(0, 81, 45, 36)`，
# A 相机没有导星。旋转焦平面约 `-0.06°` 后，四台相机变成 `(9, 81, 54, 36)`，
# 因此满足要求。
# 
# 单颗星验证通过后，下面把同一算法扩展到全部初始存在盲相机的中央星。
# 

# ## 12. 全部初始盲相机中央星
# 
# 第一项任务在全样本中找出了 `11,132` 颗至少有一台盲相机的中央星。
# 对每颗星计算 `(-45°, 45°)` 内的可行旋转角：
# 
# - 找到可行角：记录离 0° 最近的旋转角；
# - 找不到可行角：记录为无解，不能强行编造角度；
# - 再按银纬分箱统计可解比例。
# 
# 逐颗结果保存在 `focal_rotation_all_blind.csv`，最需要关注的列是：
# 
# - `solved`：是否找到可行旋转；
# - `rotation_deg`：找到的旋转角，正负号表示旋转方向；
# - `rotated_count_A/B/C/D`：旋转后四台相机各自的导星数。
# 

# In[5]:


import pandas as pd
from IPython.display import display

rotation_csv = DATA_DIR / "focal_rotation_all_blind.csv"
rotation_results = pd.read_csv(rotation_csv)

solved = rotation_results["solved"]
solved_rotation = rotation_results.loc[solved, "rotation_deg"]

summary_table = pd.DataFrame(
    {
        "数量": [
            len(rotation_results),
            int(solved.sum()),
            int((~solved).sum()),
        ],
        "占初始盲相机案例比例": [
            "100.00%",
            f"{100 * solved.mean():.2f}%",
            f"{100 * (~solved).mean():.2f}%",
        ],
    },
    index=["初始盲相机中央星", "可旋转解决", "仍无解"],
)

display(summary_table)
print(
    "可解案例的绝对旋转角分位数："
    f"中位数={solved_rotation.abs().median():.2f}°, "
    f"90%={solved_rotation.abs().quantile(0.90):.2f}°, "
    f"99%={solved_rotation.abs().quantile(0.99):.2f}°"
)

rotation_results["b_bin"] = pd.cut(
    rotation_results["galactic_b_deg"],
    bins=np.arange(20, 95, 5),
    right=False,
)
latitude_summary = (
    rotation_results.groupby("b_bin", observed=True)["solved"]
    .agg(样本数="count", 解决比例="mean")
)
latitude_summary["解决比例"] = (
    100 * latitude_summary["解决比例"]
).round(2)
display(latitude_summary)


# In[6]:


from IPython.display import Image, display

summary_plot = DATA_DIR / "focal_rotation_all_blind_summary.png"
display(Image(filename=str(summary_plot)))


# ### 全部结果
# 
# - 初始盲相机中央星：`11,132` 颗；
# - 可用 `<45°` 旋转解决：`3,841` 颗，占 `34.50%`；
# - 仍无解：`7,291` 颗，占 `65.50%`；
# - 可解案例的绝对旋转角中位数为 `1.83°`，90% 分位为 `22.54°`；
# - 旋转方向为负的案例 `2,620` 颗，正的案例 `1,221` 颗。
# 
# 低银纬的盲相机主要由导星在方向上的空缺造成，旋转只有约 21–28% 能补救；
# 在 `60–80°` 银纬，很多盲相机是“相机方向没对上导星”，旋转解决率升到约 62–65%。
# 更高银纬导星本身稀少，解决率又下降。
# 
