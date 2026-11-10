# 涡扇发动机剩余寿命预测（NASA C-MAPSS）

基于 **NASA C-MAPSS**（Commercial Modular Aero-Propulsion System Simulation）公开的涡扇发动机退化数据，从 21 个传感器和 3 个运行设置预测每台发动机的**剩余使用寿命（RUL，单位：循环）**。四个子集（FD001–FD004）覆盖 1 或 6 种工况、1 或 2 种故障模式，在**官方测试集**上用 RMSE 和 PHM08 非对称评分评估。

**English summary.** This portfolio project predicts remaining useful life (RUL, in cycles) of turbofan engines from 21 sensors and 3 operating settings in the NASA C-MAPSS benchmark (Saxena et al., PHM08). Models are trained on the official training trajectories and scored on the official truncated test set (the last window of each test engine). v1 uses a window of 30 cycles and an RUL cap of 125, comparing Ridge / LightGBM with 1D-CNN, LSTM, a small Transformer, and an equal-weight deep ensemble. v2 selects the window and cap on validation only, adds health-indicator and operating-condition features, trains with 5-fold engine-level CV, and stacks LightGBM / CNN / LSTM with NNLS weights. Best result: the v2 NNLS ensemble reaches a mean **uncapped** test RMSE of **16.67**, versus **20.91** for the best v1 model (LightGBM). The author can explain every part of the method and the code.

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
| 评估 | 每台测试发动机只取**最后一个窗口**；主指标是真实 RUL **不截断** 的 RMSE；同时报告把真实 RUL 截断到 125 的 RMSE（与 v1、部分文献同一口径），以及 PHM08 评分（晚预测惩罚更重） |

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
| **v1** | 分段线性 RUL 标签（上限 125）；FD002/FD004 用 KMeans(6) 按工况分别做 z-score；去掉常值传感器，保留 14 个；窗口长度 30；Ridge / LightGBM（窗口统计特征）；1D-CNN / LSTM / 小型 Transformer（3 个种子平均）及深度模型等权集成；按发动机 80/20 划分做早停 |
| **v2** | 窗口（30/40/50）和 RUL 上限（120–140）只用验证集做坐标搜索；健康指标（本机前 15 个循环均值作基线，HI = EMA − 基线）、多尺度 EMA、短期斜率、服役循环数，以及 FD002/FD004 的工况 one-hot 与历史占比；按发动机 5 折训练，测试预测取 5 折平均；在 OOF 验证预测上用 NNLS / 逆 RMSE / 等权三种方式集成 LightGBM、CNN、LSTM（去掉了 v1 中更慢也更弱的 Transformer） |

**无泄漏评估**：测试标签只在最后算分时使用。窗口、上限、早停、集成权重和「按验证集选出的模型」全部只看验证集 / OOF。v2 的验证指标 `val_testlike` 会在验证发动机上模拟官方测试的随机截断，并用**不截断**的真实 RUL 评分，口径与主指标一致；截断比例来自测试输入的序列长度和训练集寿命分布，**不用测试标签**。

---

## 结果

以下数字均来自本仓库 `results/` 中的 JSON（GPU 实测：v1 约 5.4 分钟，v2 约 7.9 分钟）。单位是循环。

**最佳结果：v2 的 NNLS 加权集成，四个子集平均不截断 RMSE 16.67**，比 v1 最好的 LightGBM（20.91）降低 4.24。提升主要来自 FD002（26.94 → 20.44）和 FD004（27.25 → 20.39）。

### v1 vs v2（测试 RMSE，真实 RUL 不截断）

| 模型 | FD001 | FD002 | FD003 | FD004 | 平均 |
|------|------:|------:|------:|------:|-----:|
| v1 LightGBM | 13.86 | 26.94 | 15.60 | 27.25 | 20.91 |
| v1 集成（深度模型等权） | 15.29 | 26.69 | 15.14 | 26.53 | 20.91 |
| v1 事后看测试集选的最好模型（仅对照，不作选择依据） | 13.86 | 26.69 | 15.01 | 26.45 | 20.50 |
| v2 LightGBM | 13.77 | 20.89 | 12.75 | 21.24 | 17.16 |
| **v2 NNLS 集成（主结果）** | **13.00** | **20.44** | 12.86 | 20.39 | **16.67** |
| v2 按验证集选出的模型 | 13.01 | 20.44 | 12.86 | **20.36** | **16.67** |

等权集成在测试集上的平均是 16.62，略好于 NNLS 的 16.67。报告以验证集选择和预先指定的主集成 **ens_nnls** 为准（均为 16.67），不事后改用测试集上更好的集成。

![v1 vs v2](results/v2/fig_v1_vs_v2.png)

### v1：基线（窗口 30，RUL 上限 125）

#### 测试 RMSE（真实 RUL 不截断）

| 模型 | FD001 | FD002 | FD003 | FD004 | 平均 |
|------|------:|------:|------:|------:|-----:|
| Ridge | 17.18 | 29.19 | 17.62 | 30.12 | 23.53 |
| LightGBM | **13.86** | 26.94 | 15.60 | 27.25 | **20.91** |
| 1D-CNN | 15.72 | 27.02 | 15.65 | 27.08 | 21.37 |
| LSTM | 16.15 | 26.92 | **15.01** | **26.45** | 21.13 |
| Transformer | 15.69 | 27.37 | 16.78 | 27.13 | 21.74 |
| 集成（CNN+LSTM+Transformer 等权） | 15.29 | **26.69** | 15.14 | 26.53 | **20.91** |

#### 测试 RMSE（真实 RUL 也截断到 125）

| 模型 | FD001 | FD002 | FD003 | FD004 |
|------|------:|------:|------:|------:|
| Ridge | 15.82 | 16.95 | 15.71 | 19.11 |
| LightGBM | 12.71 | 14.09 | 13.92 | 14.99 |
| 1D-CNN | 14.42 | 14.49 | 13.84 | 15.63 |
| LSTM | 14.85 | 14.30 | 13.74 | 14.65 |
| Transformer | 14.34 | 15.29 | 15.50 | 16.05 |
| 集成 | 13.92 | 13.93 | 13.62 | 14.82 |

#### PHM08 Score（越小越好）

| 模型 | FD001 | FD002 | FD003 | FD004 |
|------|------:|------:|------:|------:|
| Ridge | 509 | 12649 | 465 | 7684 |
| LightGBM | 299 | 8089 | 388 | 5219 |
| 1D-CNN | 449 | 8976 | 415 | 4875 |
| LSTM | 510 | 9006 | 445 | 4496 |
| Transformer | 397 | 9650 | 578 | 4754 |
| 集成 | 393 | 8520 | 414 | 4382 |

![v1 predicted vs true](results/v1/fig_pred_vs_true.png)

![v1 RMSE and PHM08 score](results/v1/fig_rmse_score.png)

### v2：优化（验证集选窗口 / 上限，5 折，加权集成）

各子集由验证集选出的设置：FD001 窗口 50、上限 140，模型 `ens_equal`；FD002 窗口 40、上限 140，模型 `ens_nnls`；FD003 窗口 30、上限 140，模型 `ens_nnls`；FD004 窗口 30、上限 140，模型 `ens_equal`。四个子集的上限都被选成了 140。

NNLS 权重大致把 Ridge 置零，主要分给 LightGBM、CNN 和 LSTM（例如 FD002：0 / 0.29 / 0.20 / 0.51）。

#### 测试 RMSE（真实 RUL 不截断）

| 模型 | FD001 | FD002 | FD003 | FD004 | 平均 |
|------|------:|------:|------:|------:|-----:|
| Ridge | 18.79 | 25.49 | 17.47 | 26.74 | 22.12 |
| LightGBM | 13.77 | 20.89 | 12.75 | 21.24 | 17.16 |
| 1D-CNN | 13.63 | 21.02 | 13.36 | 20.43 | 17.11 |
| LSTM | 13.69 | 20.35 | 13.44 | 20.30 | 16.95 |
| **NNLS 集成** | **13.00** | **20.44** | 12.86 | 20.39 | **16.67** |
| 逆 RMSE 加权 | 13.12 | 20.89 | 12.68 | 21.08 | 16.94 |
| 等权集成 | 13.01 | 20.53 | **12.57** | 20.36 | 16.62 |
| 按验证集选出的模型 | 13.01 | 20.44 | 12.86 | 20.36 | 16.67 |

#### 测试 RMSE（真实 RUL 截断到 125，与 v1 同口径）

| 模型 | FD001 | FD002 | FD003 | FD004 | 平均 |
|------|------:|------:|------:|------:|-----:|
| Ridge | 18.04 | 16.29 | 16.29 | 18.87 | 17.37 |
| LightGBM | 13.21 | 12.38 | 12.02 | 13.63 | 12.81 |
| 1D-CNN | 13.24 | 13.30 | 12.57 | 12.65 | 12.94 |
| LSTM | 13.22 | 12.81 | 12.91 | 13.10 | 13.01 |
| **NNLS 集成** | **12.49** | 12.46 | 12.20 | **12.62** | **12.44** |
| 逆 RMSE 加权 | 12.52 | **12.16** | **11.77** | 12.90 | 12.34 |
| 等权集成 | 12.51 | 12.47 | 11.85 | 12.65 | 12.37 |
| 按验证集选出的模型 | 12.51 | 12.46 | 12.20 | 12.65 | 12.45 |

v1 最好的 LightGBM 在同一口径下约为 12.71 / 14.09 / 13.92 / 14.99（平均约 13.93）。上限选得更高的子集在这个「真实 RUL 仍截到 125」的口径下可能略吃亏，但 v2 仍然全面更好。

#### PHM08 Score（越小越好）

| 模型 | FD001 | FD002 | FD003 | FD004 | 平均 |
|------|------:|------:|------:|------:|-----:|
| Ridge | 603 | 5481 | 566 | 4782 | 2858 |
| LightGBM | 311 | 2769 | 402 | 2807 | 1572 |
| 1D-CNN | 332 | 2911 | 486 | 2084 | 1454 |
| LSTM | 371 | 2527 | 557 | 2105 | 1390 |
| **NNLS 集成** | 303 | **2578** | 479 | 2184 | 1386 |
| 逆 RMSE 加权 | **291** | 2785 | **377** | 2249 | 1426 |
| 等权集成 | 299 | 2626 | 439 | **2173** | 1384 |
| 按验证集选出的模型 | 299 | 2578 | 479 | 2173 | 1382 |

FD004 的 PHM08 评分从 v1 LightGBM 的 5219 降到 NNLS 集成的 2184。上限越高，模型越敢预测更长的寿命，这个对晚预测惩罚更重的指标需要和 RMSE 一起看。

![v2 predicted vs true](results/v2/fig_v2_pred_vs_true.png)

![v2 RMSE and ensemble weights](results/v2/fig_v2_rmse_weights.png)

![v2 validation selection](results/v2/fig_v2_val_selection.png)

![v2 RUL trajectories](results/v2/fig_v2_rul_trajectories.png)

### 文献参考值（仅供对照，不是直接排名）

下表摘自 [PMC7764061](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7764061/) Table 2（Babu 2016 CNN、Zheng 2017 LSTM、Li 2018 DCNN）。**评估协议并不完全相同**，只能作参考，不能当作本项目的排名依据。

| 文献方法 | FD001 | FD002 | FD003 | FD004 | 平均 |
|----------|------:|------:|------:|------:|-----:|
| CNN (Babu 2016) | 18.45 | 30.29 | 19.82 | 29.16 | 24.43 |
| LSTM (Zheng 2017) | 16.14 | 24.49 | 16.18 | 28.17 | 21.24 |
| DCNN (Li 2018) | 12.61 | 22.36 | 12.64 | 23.31 | 17.73 |

v2 平均不截断 RMSE 16.67，已经好于表中的 Zheng 2017 LSTM（21.24），也略好于 Li 2018 DCNN（17.73）。再次强调：设置不完全一样，这只是对照，不是直接排名。

**截断对不截断 RMSE 的影响**：v1 在上限 125 下，若预测恰好等于 `min(真实 RUL, 125)`，理论下限是 FD001 3.74、FD002 18.32、FD003 4.71、FD004 19.53。v2 把上限选到 140 之后，对应下限降到 0.54 / 12.55 / 0.91 / 13.25。FD002 / FD004 测试集里仍有真实寿命超过上限的发动机，所以这两个子集的不截断误差会偏高。和文献对比时要注意口径。

---

## 评估上需要说明的几点

- **选择过程只用验证集**。窗口、上限、早停、集成权重，以及每个子集「选中的模型」，全部只看验证 / OOF；**测试标签不参与任何训练或选择**，只用于最终报告。
- **训练用的 RUL 上限会影响不截断 RMSE**。上限为 125 时，模型几乎不会预测到 125 以上，而 FD002 / FD004 测试集里有不少真实 RUL > 125 的发动机，不截断误差会被抬高。v2 用与测试同口径的验证指标把上限选成 140，主要就是为了这一点。用于对照的 `RMSE_capped` 则一律把真实 RUL 截断到 125。
- **OOF 集成权重略偏乐观**。LightGBM 早停用的是该折验证集，OOF 验证分数因此略偏乐观；集成权重也是在这些 OOF 验证预测上拟合的。测试分数不受影响。
- v1 结果文件里的 `BEST` 是看完测试结果后选的，只用于画图，不应当作模型选择的依据。上面 v1 的「最佳」按四个子集的平均测试 RMSE 报告（LightGBM 与集成同为 20.91），并单独列出了事后看测试集的对照行。

---

## 局限

- FD002 / FD004 的不截断 RMSE 仍会被 RUL 上限部分抬高，不能直接和「真实 RUL 也截断到 125」的论文数字比。
- 这是仿真数据，四个子集的工况 / 故障模式组合是固定的，不能直接外推到真实发动机或其他机型。
- 窗口和上限的坐标搜索只用 LightGBM 在第 0 折验证集上进行，深度模型沿用同一组设置，不一定对 CNN / LSTM 也最优。

---

## 如何运行

### 在 GPU 笔记本中

1. 导入 `notebooks/02_optimized.ipynb`（或 v1：`01_baseline.ipynb`）
2. 把 C-MAPSS 数据挂到输入目录（例如数据集 `behrad3d/nasa-cmaps`），或设置环境变量 `CMAPSS_ROOT`
3. 选用 GPU 后 Run All。代码会递归查找 `train_FD001.txt`

冒烟测试：`QUICK=1 SUBSETS=FD001`。只检查特征与 LightGBM 时可以再加 `NO_DEEP=1`。

### 本地

```bash
git clone <this-repo>
cd cmapss-engine-rul-prediction
pip install -r requirements.txt
# 将 CMaps/ 放到 ./data/CMaps/，或：
CMAPSS_ROOT=/path/to/CMaps python src/cmapss_v2_optimized.py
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
│   ├── 01_baseline.ipynb         # v1
│   └── 02_optimized.ipynb        # v2
├── src/
│   ├── cmapss_v1_baseline.py     # 与 01 等价的脚本
│   └── cmapss_v2_optimized.py    # 与 02 等价的脚本
└── results/
    ├── v1/                       # v1 GPU 实测输出（JSON / CSV / 图）
    └── v2/                       # v2 GPU 实测输出
```

---

## 引用与许可

- **数据**：Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *IEEE Aerospace Conference / PHM08*；NASA Ames PCoE, Turbofan Engine Degradation Simulation Data Set。
- **文献对照表**：RMSE 参考值摘自 PMC7764061 Table 2，仅供参考。
- **代码**：MIT License © 2026 xqj0423
- 本仓库仅供学习与作品集展示。作者可以讲解每一部分的思路与实现。
