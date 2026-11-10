# 涡扇发动机剩余寿命预测（NASA C-MAPSS）

基于 **NASA C-MAPSS**（Commercial Modular Aero-Propulsion System Simulation）公开的涡扇发动机退化数据，从 21 个传感器和 3 个运行设置预测每台发动机的**剩余使用寿命（RUL，单位：循环）**。四个子集（FD001–FD004）覆盖 1 或 6 种工况、1 或 2 种故障模式，在**官方测试集**上用 RMSE 和 PHM08 非对称评分评估。

**English summary.** This portfolio project predicts remaining useful life (RUL, in cycles) of turbofan engines from 21 sensors and 3 operating settings in the NASA C-MAPSS benchmark (Saxena et al., PHM08). Models are trained on the official training trajectories and scored on the official truncated test set (the last window of each test engine). v1 uses a window of 30 cycles and an RUL cap of 125, comparing Ridge / LightGBM with 1D-CNN, LSTM, a small Transformer, and an equal-weight deep ensemble. Best v1 result: LightGBM and the deep ensemble both reach a mean **uncapped** test RMSE of **20.91**. The author can explain every part of the method and the code.

> 本仓库用于学习与作品集展示。作者可以讲解每一部分的思路与实现。

---

## 数据

原始数据**不包含**在本仓库中，请自行获取后放到本地或在笔记本中挂载：

- **NASA Prognostics Center of Excellence (PCoE)** 数据仓库中的 *Turbofan Engine Degradation Simulation Data Set*（Saxena & Goebel, 2008）：<https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/>
- 或使用同名公开拷贝，Kaggle 数据集名：`behrad3d/nasa-cmaps`（目录中通常有 `CMaps/train_FD001.txt` 等文件）

需要的文件（每个子集一套）：`train_FD00x.txt`、`test_FD00x.txt`、`RUL_FD00x.txt`。脚本会从 `CMAPSS_ROOT`、`./data` 等路径递归查找 `train_FD001.txt`。

| 项目 | 内容 |
|------|------|
| 信号 | 每个循环一行：发动机编号、循环数、3 个运行设置、21 个传感器（s1–s21） |
| 标签 | 训练轨迹跑到失效；测试轨迹在失效前被截断，官方 `RUL_FD00x.txt` 给出截断时刻还剩多少个循环 |
| 评估 | 每台测试发动机只取**最后一个窗口**；主指标是真实 RUL **不截断** 的 RMSE；同时报告把真实 RUL 截断到 125 的 RMSE，以及 PHM08 评分（晚预测惩罚更重） |

| 子集 | 训练 / 测试发动机 | 工况 | 故障模式 |
|------|------------------|------|----------|
| FD001 | 100 / 100 | 1（海平面） | 1（高压压气机 HPC 退化） |
| FD002 | 260 / 259 | 6 | 1（HPC） |
| FD003 | 100 / 100 | 1 | 2（HPC + 风扇） |
| FD004 | 249 / 248 | 6 | 2（HPC + 风扇） |

---

## 方法概览

| 版本 | 内容 |
|------|------|
| **v1** | 分段线性 RUL 标签（上限 125）；FD002/FD004 用 KMeans(6) 按工况分别做 z-score；去掉常值传感器，保留 14 个；窗口长度 30；Ridge / LightGBM（窗口统计特征）；1D-CNN / LSTM / 小型 Transformer（3 个种子平均）及深度模型等权集成 |
| **v2** | 计划：用验证集选择窗口和 RUL 上限、加入健康指标与工况特征、按发动机 5 折训练、验证集加权集成（详见后续提交） |

**无泄漏评估**：按**发动机编号**划分训练 / 验证（80/20），验证集只用于早停和 LightGBM 迭代数；归一化参数只在训练部分拟合。测试标签不参与任何训练或选择。

---

## 结果

以下数字均来自本仓库 `results/v1/` 中的 JSON（GPU 实测，约 5.4 分钟）。单位是循环。

**最佳结果：LightGBM 与深度模型等权集成，四个子集平均不截断 RMSE 均为 20.91。** LightGBM 在 FD001 最好（13.86），LSTM 在 FD003 / FD004 略好。

### 测试 RMSE（真实 RUL 不截断）

| 模型 | FD001 | FD002 | FD003 | FD004 | 平均 |
|------|------:|------:|------:|------:|-----:|
| Ridge | 17.18 | 29.19 | 17.62 | 30.12 | 23.53 |
| LightGBM | **13.86** | 26.94 | 15.60 | 27.25 | **20.91** |
| 1D-CNN | 15.72 | 27.02 | 15.65 | 27.08 | 21.37 |
| LSTM | 16.15 | 26.92 | **15.01** | **26.45** | 21.13 |
| Transformer | 15.69 | 27.37 | 16.78 | 27.13 | 21.74 |
| 集成（CNN+LSTM+Transformer 等权） | 15.29 | **26.69** | 15.14 | 26.53 | **20.91** |

### 测试 RMSE（真实 RUL 也截断到 125）

部分论文这样报告。同一模型在这个口径下数字会明显更小，尤其是 FD002 / FD004。

| 模型 | FD001 | FD002 | FD003 | FD004 |
|------|------:|------:|------:|------:|
| Ridge | 15.82 | 16.95 | 15.71 | 19.11 |
| LightGBM | 12.71 | 14.09 | 13.92 | 14.99 |
| 1D-CNN | 14.42 | 14.49 | 13.84 | 15.63 |
| LSTM | 14.85 | 14.30 | 13.74 | 14.65 |
| Transformer | 14.34 | 15.29 | 15.50 | 16.05 |
| 集成 | 13.92 | 13.93 | 13.62 | 14.82 |

### PHM08 Score（越小越好）

晚预测（预测的 RUL 比实际长）惩罚更重，因为相当于发动机可能在维修前失效。

| 模型 | FD001 | FD002 | FD003 | FD004 |
|------|------:|------:|------:|------:|
| Ridge | 509 | 12649 | 465 | 7684 |
| LightGBM | 299 | 8089 | 388 | 5219 |
| 1D-CNN | 449 | 8976 | 415 | 4875 |
| LSTM | 510 | 9006 | 445 | 4496 |
| Transformer | 397 | 9650 | 578 | 4754 |
| 集成 | 393 | 8520 | 414 | 4382 |

### 文献参考值（仅供对照，不是直接排名）

下表摘自 [PMC7764061](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7764061/) Table 2（Babu 2016 CNN、Zheng 2017 LSTM、Li 2018 DCNN）。**评估协议并不完全相同**，只能作参考，不能当作本项目的排名依据。

| 文献方法 | FD001 | FD002 | FD003 | FD004 | 平均 |
|----------|------:|------:|------:|------:|-----:|
| CNN (Babu 2016) | 18.45 | 30.29 | 19.82 | 29.16 | 24.43 |
| LSTM (Zheng 2017) | 16.14 | 24.49 | 16.18 | 28.17 | 21.24 |
| DCNN (Li 2018) | 12.61 | 22.36 | 12.64 | 23.31 | 17.73 |

v1 平均水平好于 Babu 2016 的 CNN，接近 Zheng 2017 的 LSTM，还没有到 Li 2018 的 DCNN（他们平均约 17.73）。

**截断对不截断 RMSE 的影响**：如果模型预测恰好等于 `min(真实 RUL, 125)`，不截断 RMSE 的理论下限是 FD001 3.74、FD002 18.32、FD003 4.71、FD004 19.53。FD002 / FD004 测试集里有不少发动机的真实寿命超过 125，而模型几乎不会预测到这个上限以上，所以这两个子集的不截断误差会偏高。和文献对比时要注意口径。

![v1 predicted vs true](results/v1/fig_pred_vs_true.png)

![v1 RMSE and PHM08 score](results/v1/fig_rmse_score.png)

![v1 RUL trajectories](results/v1/fig_rul_trajectories.png)

### v2：优化（TODO：待写入本仓库）

> **TODO**：v2 结果稍后单独提交。运行 `notebooks/02_optimized.ipynb` 后，用 `results/v2/results_v2.json` 的实测值更新本节。

---

## 评估上需要说明的几点

- 训练 / 验证按发动机划分，验证集只用于早停和 LightGBM 迭代数；**测试标签不参与任何训练或选择**。
- FD002 / FD004 先按 KMeans(6) 工况分组再做 z-score，这是这两个子集能学好的关键。
- 深度模型为 3 个种子平均；集成为 CNN / LSTM / Transformer 的等权平均。
- 结果文件里的 `BEST` 是看完测试结果后选的，只用于画图，**不应当作模型选择的依据**（严格来说应以验证集选）。上面表格报告的是全部模型，平均最好的是 LightGBM（与集成同为 20.91）。

---

## 局限

- FD002 / FD004 的不截断 RMSE 会被 RUL 上限明显抬高，不能直接和「真实 RUL 也截断到 125」的论文数字比。
- 这是仿真数据，四个子集的工况 / 故障模式组合是固定的，不能直接外推到真实发动机或其他机型。
- 窗口长度和上限在 v1 里是按文献惯例固定的，没有按验证集搜索。

---

## 如何运行

### 在 GPU 笔记本中

1. 导入 `notebooks/01_baseline.ipynb`
2. 把 C-MAPSS 数据挂到输入目录（例如数据集 `behrad3d/nasa-cmaps`），或设置环境变量 `CMAPSS_ROOT`
3. 选用 GPU 后 Run All。代码会递归查找 `train_FD001.txt`

冒烟测试：`QUICK=1 SUBSETS=FD001`。

### 本地

```bash
git clone <this-repo>
cd cmapss-engine-rul-prediction
pip install -r requirements.txt
# 将 CMaps/ 放到 ./data/CMaps/，或：
CMAPSS_ROOT=/path/to/CMaps python src/cmapss_v1_baseline.py
```

---

## 仓库结构

```
cmapss-engine-rul-prediction/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 01_baseline.ipynb        # v1
├── src/
│   └── cmapss_v1_baseline.py    # 与 01 等价的脚本
└── results/
    └── v1/                      # v1 GPU 实测输出（JSON / CSV / 图）
```

---

## 引用与许可

- **数据**：Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *IEEE Aerospace Conference / PHM08*；NASA Ames PCoE, Turbofan Engine Degradation Simulation Data Set。
- **文献对照表**：RMSE 参考值摘自 PMC7764061 Table 2，仅供参考。
- **代码**：MIT License © 2026 xqj0423
- 本仓库仅供学习与作品集展示。作者可以讲解每一部分的思路与实现。
