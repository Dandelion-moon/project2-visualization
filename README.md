# 项目二：Iris 分类器可视化（Matplotlib）

> 课程：Python 程序设计（2026）· 项目二
> 姓名：王旭　学号：2025681094　班级：01 班　学院：人工智能学院　指导教师：舒婷
> 仓库：https://github.com/Dandelion-moon/project2-visualization

本项目使用 **Matplotlib + NumPy + scikit-learn**，把 Iris 数据集上拟合的分类器
“画出来”，完成课程要求的四个可视化任务，并额外实现一个可解释的训练过程回放扩展：

1. **Task #1 比较两个分类器**：在同一对坐标（花瓣长 $x_3$、花瓣宽 $x_4$，单位 cm）
   和同一训练/验证划分下，比较逻辑回归与随机森林的 2D 决策区域和逐类概率图；
2. **Task #2 3D 决策平面**：在（花萼宽 $x_2$、花瓣长 $x_3$、花瓣宽 $x_4$）三维空间中
   画出二分类器 $P(\text{virginica})=0.5$ 的决策平面；
3. **Task #3 3D 概率**：在三维探针网格上按 $P(\text{virginica})$ 着色，固定 0–1 色标；
4. **Task #4 扩展**：回放 `data/learning_states.npz` 中保存的 301 个模型状态，
   展示决策区域如何随训练推进而移动，并核对回放精度与 `learning_history.csv` 一致。

## 数据与实验设置

| 项目 | 设置 |
| --- | --- |
| 数据 | `sklearn.datasets.load_iris`（150 朵花，3 类，每类 50 朵） |
| Task #1 特征 | `X = iris.data[:, 2:4]`，即花瓣长 $x_3$、花瓣宽 $x_4$（cm） |
| Task #1 划分 | 分层划分，训练 105 行 / 验证 45 行，`random_state=42` |
| Task #1 预处理 | `StandardScaler` 只在训练行上拟合，验证与探针复用同一 scaler |
| Task #1 模型 | `LogisticRegression(max_iter=500)`、`RandomForestClassifier(n_estimators=100, random_state=42)` |
| Task #2/#3 特征 | `iris.data[mask, [1,2,3]]`，即花萼宽 $x_2$、花瓣长 $x_3$、花瓣宽 $x_4$（原始 cm） |
| Task #2/#3 模型 | 二分类逻辑回归（versicolor=1 vs virginica=2），用全部 100 行非 setosa 样本拟合 |
| Task #4 状态 | `learning_states.npz`：`weights[301,2,3]`、`biases[301,3]`；作用于标准化后的花瓣长/宽 |

## 项目结构

```text
project2-visualization/
├── main.py                  # 课程提供的流程：加载数据、拟合模型、调用绘图函数
├── tasks.py                 # 四个必做绘图函数（TODO A–D）+ Task #4 的 draw_frame
├── extension.py             # Task #4 扩展：回放 301 个保存状态，生成图与 GIF
├── requirements.txt         # numpy、matplotlib、scikit-learn、Pillow
├── data/
│   ├── learning_history.csv # 301 个 epoch 的训练/验证精度
│   └── learning_states.npz  # 301 组保存的 (W, b)
├── task-sources/            # 课程 Task-1–4 讲义 PDF（原样保留）
├── outputs/                 # 运行 main.py / extension.py 生成的图
├── report/                  # 实验报告（LaTeX 源码 + 编译好的 PDF）
└── README.md
```

## 运行

```bash
python -m pip install -r requirements.txt
python main.py --completed        # 生成 6 张必做图 + Task #4 扩展输出
```

`main.py --completed` 会：
- 输出两个分类器的验证精度（逻辑回归 91.1%、随机森林 95.6%）；
- 生成 Task #1–3 的 6 张图；
- 调用 `extension.py` 生成 Task #4 的回放图、精度曲线、GIF 与状态核对 JSON。

也可以单独运行扩展：

```bash
python extension.py
```

## 生成结果

| 输出 | 内容 |
| --- | --- |
| `outputs/logistic_regions.png` | Task #1 逻辑回归决策区域 + 观测样本 |
| `outputs/logistic_probabilities.png` | Task #1 逻辑回归三类概率图（统一 0–1 色标） |
| `outputs/forest_regions.png` | Task #1 随机森林决策区域 + 观测样本 |
| `outputs/forest_probabilities.png` | Task #1 随机森林三类概率图 |
| `outputs/boundary_3d.png` | Task #2 $P(\text{virginica})=0.5$ 决策平面 |
| `outputs/probability_3d.png` | Task #3 3D 探针网格上的 $P(\text{virginica})$ |
| `outputs/extension_learning_replay.png` | Task #4 六个 epoch 的决策区域回放 |
| `outputs/extension_accuracy.png` | Task #4 训练/验证精度曲线 |
| `outputs/extension_learning.gif` | Task #4 每 2 个 epoch 的决策区域动画 |
| `outputs/extension_state_check.json` | Task #4 回放精度与 CSV 的核对结果 |

## 关键结论

- Task #1：随机森林在验证集上 43/45 正确（95.6%），逻辑回归 41/45（91.1%）。
  逻辑回归学出的是近似线性的边界；随机森林出现轴对齐的阶梯状区域。
- Task #2：二分类逻辑回归的 logit 是 $s=w_2x_2+w_3x_3+w_4x_4+b$，
  $s=0$ 解出 $x_4=-(w_2x_2+w_3x_3+b)/w_4$，因此边界是一个平面。
- Task #3：3D 探针是“选定的模型输入”而不是新的观测；同一 0–1 色标下，
  高 $P(\text{virginica})$ 区域与 Task #2 平面的 virginica 一侧一致。
- Task #4：回放的 301 个状态与 `learning_history.csv` 的逐 epoch 精度完全一致
  （最大误差 0.0）；第 300 个 epoch 在 45 朵验证花上正确 41 朵；
  17 个验证错误中 3 个 virginica 被判成 versicolor、1 个 versicolor 被判成 virginica。

## 实验报告

`report/项目二实验报告-王旭-2025681094.pdf`（SZU 实验报告 LaTeX 模板，正文 8 页以内），
LaTeX 源码在 `report/main.tex`，编译方式见 `report/README.md`。

## 说明与致谢

- 课程提供：`main.py` 的数据/模型管线、`data/` 保存的模型状态与精度历史、
  `task-sources/` 的 Task-1–4 讲义。
- 本人完成：`tasks.py` 四个绘图函数与 `draw_frame`、`extension.py` 扩展、
  `outputs/` 的图与报告；`main.py` 仅增加了对扩展的调用。
- 报告模板来自 SZU 人工智能学院 `Experiment-Report-Template-SZU`（Ting Shu 2026 年 10 月更新版）。
- 实现与报告写作使用 AI 编程助手辅助核对 API 与排版，所有数值结果均由本人运行代码得到。
