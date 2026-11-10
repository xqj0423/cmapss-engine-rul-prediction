# src

脚本与 notebooks 中的同名实验逻辑完全一致（notebook 由脚本按 `# %%` 分隔转换而来），可在本地直接运行：

| 脚本 | 对应 Notebook |
|------|---------------|
| `cmapss_v1_baseline.py` | `notebooks/01_baseline.ipynb` |

```bash
# 数据目录需包含 train_FD001.txt、test_FD001.txt、RUL_FD001.txt（以及 FD002–FD004）
CMAPSS_ROOT=/path/to/CMaps python cmapss_v1_baseline.py
# 快速冒烟（少量 epoch、1 个种子；也可只跑部分子集）
CMAPSS_ROOT=/path/to/CMaps QUICK=1 SUBSETS=FD001 python cmapss_v1_baseline.py
```

产物写入 `./outputs/`（Kaggle 上为 `/kaggle/working/`）。脚本会从 `CMAPSS_ROOT`、`./data` 等路径递归查找 `train_FD001.txt`。
