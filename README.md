# 小项目二 · 分类器决策区域可视化（Matplotlib）

用 Matplotlib 把「已经训练好的分类器」画成人能读的图：每个（花瓣长、花瓣宽）位置上
哪个物种胜出、模型有多自信、以及三特征线性模型的 0.5 决策面在三维空间里长什么样。

数据加载与模型拟合全部保留在课程提供的 `main.py` 中，本仓库新增的是**绘图函数**
（`tasks.py` 里四个必做函数 + `draw_frame` 钩子）和一个**自选扩展**（`extension.py`）。
绘图函数只读取已训练的模型或已算好的概率数组，不在作图过程中重新拟合。

数据集为 scikit-learn 自带的 Iris（无需下载）。

---

## 目录结构

```
project2/
├── main.py                 # 课程提供：载入数据、切分、拟合、调用绘图函数
├── tasks.py                # 本作业完成：四个绘图函数 + Task4 回放钩子
├── extension.py            # 本作业完成：Task4 扩展（叠加图 + 学习状态回放）
├── requirements.txt        # 依赖清单
├── data/
│   ├── learning_history.csv   # 课程提供：301 个 epoch 的训练/验证准确率
│   └── learning_states.npz    # 课程提供：301 组 (W, b)，标准化学输入
├── outputs/                # 运行后生成的图（9 张 PNG）
├── report/
│   ├── project2-report.tex    # 实验报告 LaTeX 源码（XeLaTeX 编译）
│   ├── console_main.txt       # main.py 的真实终端输出
│   ├── console_extension.txt  # extension.py 的真实终端输出
│   └── figs/                  # 报告用图（outputs 副本 + 终端截图）
├── README.md
└── .gitignore
```

## 环境与依赖

Python 3.13（3.10+ 均可），依赖见 `requirements.txt`：

```
numpy>=1.26,<3
matplotlib>=3.6,<4
scikit-learn>=1.3,<2
Pillow>=10,<13
```

```bash
python -m pip install -r requirements.txt
```

## 运行

```bash
# 1) 六张必做图；若仍有绘图函数抛 NotImplementedError 会以非零码退出
python main.py --completed

# 2) Task 4 扩展图（叠加图、回放图、准确率曲线）
python extension.py
```

实测终端输出（`report/console_main.txt`、`report/console_extension.txt` 为原样记录）：

```
logistic validation accuracy 0.9111111111111111
forest validation accuracy 0.9555555555555556
SAVED logistic_regions / logistic_probabilities / forest_regions
SAVED forest_probabilities / boundary_3d / probability_3d
Unfinished plotting calls: 0

saved overlay_3d.png  (3-feature model training accuracy 97.0%)
tie at x2=3.00, x3=5.00 cm  ->  x4=1.570 cm
epoch   0  train  26.7%  validation  26.7%
epoch  15  train  70.5%  validation  68.9%
epoch 300  train  97.1%  validation  91.1%
saved learning_replay.png and learning_curves.png
```

## 输出清单

| 文件 | 内容 | 对应任务 |
| --- | --- | --- |
| `outputs/logistic_regions.png` | 逻辑回归的预测区域 + 实测花朵 | Task 1 |
| `outputs/logistic_probabilities.png` | 三类概率图，统一 0–1 色标 | Task 1 |
| `outputs/forest_regions.png` | 随机森林的预测区域 + 实测花朵 | Task 1 |
| `outputs/forest_probabilities.png` | 随机森林的三类概率图 | Task 1 |
| `outputs/boundary_3d.png` | 三特征点云 + P(virginica)=0.5 平面 | Task 2 |
| `outputs/probability_3d.png` | 1815 个三维探针的概率着色 | Task 3 |
| `outputs/overlay_3d.png` | 概率探针与 0.5 平面叠在同一视图 | Task 4（扩展一） |
| `outputs/learning_replay.png` | epoch 0 / 15 / 300 在同一花瓣网格上的区域 | Task 4（扩展二） |
| `outputs/learning_curves.png` | 301 个状态的训练 / 验证准确率曲线 | Task 4（扩展二） |

## 实现要点（对照任务）

**Task 1 · 两类分类器比较**（`plot_regions`、`plot_probabilities`）

- 训练/验证切分与标准化器由 `main.py` 固定：分层抽样、`random_state=42`，
  105 行训练、45 行验证，标准化器只用训练行拟合。
- `plot_regions` 用 `contourf`，层级取类别编号的中点 `[-0.5, 0.5, 1.5, 2.5]`，
  三色分别对应 setosa / versicolor / virginica；再画 0.5、1.5 两条等值线，
  它们正好是「胜出物种发生切换」的位置；实测花朵散点叠加其上。
- 两轴单位写进标签：花瓣长 $x_3$ (cm)、花瓣宽 $x_4$ (cm)，并把坐标范围锁定在
  0.6–7.3 与 −0.1–2.8 cm，保证两个分类器在同一尺度下比较。
- `plot_probabilities` 逐类取 `probabilities[..., k]`，三块子图共用 11 个 0–1 层级，
  `set_clim(0, 1)` 固定色标，每块各配一支色条；层序由 `model.classes_` 决定。

**Task 2 · 三维 0.5 决策面**（`plot_boundary_3d`）

- 二分类逻辑回归的打分为线性式 `s = w2*x2 + w3*x3 + w4*x4 + b`，平局即 `s = 0`。
- 模型在原始厘米单位下拟合，系数直接取 `model.coef_[0]`、`model.intercept_[0]`。
- 扫描 $x_2$ 与 $x_4$ 解出 $x_3$，使曲面完整落在绘图立方体内；
  $x_2=3.00$、$x_3=5.00$ cm 时 $x_4=1.570$ cm（与课件一致）。
- 曲面半透明 `alpha=0.30` 并加线框，两侧的花朵都能看见。

**Task 3 · 三维概率场**（`plot_probability_3d`）

- 15 × 11 × 11 = 1815 个探针，`model.classes_ = [1, 2]`，virginica 是**第 2 列**
  （三类图里它是第 3 列），因此用 `list(model.classes_).index(2)` 取列，避免写死列号。
- `Normalize(0, 1)` 固定色标；实测花朵以空心圆叠加。

**Task 4 · 自选扩展**（`extension.py`、`draw_frame`）

1. 叠加图：把 Task 2 的 0.5 平面与 Task 3 的概率探针画在同一坐标系里，
   一眼能看出「离平面多远 → 置信度掉多快」。
2. 学习回放：读取 `data/learning_states.npz` 的 301 组 `(W, b)`，在固定花瓣网格上
   重画 epoch 0 / 15 / 300 的预测区域（不重新训练），并用 `learning_history.csv`
   画准确率曲线。保存状态以标准化输入评分，绘图却用厘米坐标，因此在
   `to_centimetres()` 中把 `(W, b)` 精确改写为原始单位：
   `(W/σ)·x + (b − (W/σ)·μ)`，决策函数不变，坐标轴对齐。

## 结果摘要

| 分类器 | 训练行 | 验证行 | 正确 | 验证准确率 |
| --- | --- | --- | --- | --- |
| 逻辑回归 | 105 | 45 | 41 | 91.1% |
| 随机森林（100 棵树） | 105 | 45 | 43 | 95.6% |

- 逻辑回归只画出一条直线边界；随机森林是阶梯状边界，在
  $x_3\approx5$ cm、$x_4\approx1.7$ cm 附近用小台阶切出一块 versicolor 区域。
- 两个模型都判错同一对验证花朵：versicolor(5.0, 1.7) 与 virginica(4.5, 1.7)，
  这两行的物种沿 $x_3$ 不单调，线性边界与阶梯边界都无法同时修好。
- 探针 (5.0, 1.2) cm：逻辑回归 (0.013, 0.847, 0.140)，随机森林 (0.00, 0.38, 0.62)，
  说明同一位置两模型的置信度差别很大。

## 实验报告

`report/project2-report.tex` 为报告源码（SZU 模板，**XeLaTeX** 编译）。
图与源码分离在 `report/figs/`，终端截图 `terminal_run.png` 由真实输出来渲染。
在 Overleaf 上传 `report/` 目录、把 `project2-report.tex` 设为主文档、编译器选 XeLaTeX 即可。

## 数据来源

- Iris 数据集：`sklearn.datasets.load_iris()`，随 scikit-learn 安装，无需额外下载。
- `data/learning_states.npz`、`data/learning_history.csv`：课程随项目提供，
  用于 Task 4 的「不重新训练」回放。
- 课程讲义 `Task-1.pdf` … `Task-4.pdf` 为课堂材料，未放入仓库。

## 本人贡献

完成 `tasks.py` 中四个必做绘图函数与 `draw_frame` 钩子，新增 `extension.py`
中的两项扩展、全部图件与 LaTeX 报告；`main.py`、数据文件与保存状态由课程提供。
