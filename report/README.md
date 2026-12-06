# 实验报告（SZU LaTeX 模板版）

本目录是项目二的实验报告，按课程提供的
**Experiment_Report_Template_SZU_Python2026**（深圳大学人工智能学院实验报告模板）
排版：封面、正文与最后的“指导教师批阅 / 成绩评定”页均沿用模板。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `main.tex` | 报告 LaTeX 源码（XeLaTeX 编译） |
| `figures/logistic_regions.png` | Task #1 逻辑回归决策区域 |
| `figures/forest_regions.png` | Task #1 随机森林决策区域 |
| `figures/logistic_probabilities.png` | Task #1 逻辑回归三类概率面板 |
| `figures/forest_probabilities.png` | Task #1 随机森林三类概率面板 |
| `figures/boundary_3d.png` | Task #2 3D 决策平面 |
| `figures/probability_3d.png` | Task #3 3D 概率探针 |
| `figures/extension_learning_replay.png` | Task #4 状态回放拼图 |
| `figures/extension_accuracy.png` | Task #4 精度曲线 |
| `项目二实验报告-王旭-2025681094.pdf` | 编译好的最终 PDF（**9 页 = 封面 1 页 + 正文 7 页 + 批阅页 1 页**） |

正文 7 页（≤8 页），内容包括：任务与目标、数据与实验设置、四个任务的实现细节、
Task #1–4 的全部结果图与验证集比较、错误分析、3D 解释、扩展的意义与局限、
贡献与工具说明、参考文献。

## 编译方法

### 方式一：Overleaf（推荐）

1. 打开 <https://www.overleaf.com/>，新建空白项目；
2. 上传本目录的 `main.tex` 和整个 `figures/` 文件夹（保持相对路径 `figures/...`）；
3. Menu → Compiler 选择 **XeLaTeX**，点击 Recompile。
4. 模板使用 Overleaf 自带的 `Noto Serif CJK SC`；本地无该字体时，`main.tex` 中的
   `\IfFontExistsTF` 会自动退回 Windows 宋体（SimSun）。

也可以直接使用随报告提供的 `SZU-Python2026-项目二实验报告-Overleaf.zip`：
Overleaf → **New Project → Upload Project** 选择该 zip 即可。

### 方式二：本地 XeLaTeX / Tectonic

```powershell
# 在 report/ 目录下执行，任选其一
xelatex main.tex   # 连续编译两遍，生成目录/交叉引用与 tikz 边框
xelatex main.tex

tectonic -X compile main.tex   # 或使用自带宏包下载的 Tectonic
```

## 常见编译错误

- **`Unable to load picture or PDF file 'figures/...'`**：通常是 Overleaf 工程里
  没有把 `figures/` 文件夹一起上传，或 `main.tex` 位于 `report/` 子目录而工程根目录
  没有 `report/figures/`。`main.tex` 已加入
  `\graphicspath{{figures/}{report/figures/}}`，两种结构都兼容；若仍报错，请确认
  工程根目录下存在 `figures/` 或 `report/figures/`，且 8 张 PNG 文件名与源码一致。
- **字体/`fontspec` 错误**：编译器必须选 **XeLaTeX**，不能用 pdfLaTeX。

## 重新生成报告插图

报告插图来自 `outputs/`，由 `python main.py --completed`（含 Task #4 扩展）生成。
修改代码或数据后，先运行主程序，再把 `outputs/` 中对应的 8 张 PNG 复制到
`report/figures/`，然后重新编译 `main.tex`。
