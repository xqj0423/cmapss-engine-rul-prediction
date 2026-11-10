# %% [markdown]
# # NASA C-MAPSS 发动机剩余寿命 (RUL) 预测 v2：验证集选窗口/截断上限 + 更强特征 + 5 折按发动机训练 + 验证加权集成
#
# v1（已在 Kaggle 跑完）：窗口 30、RUL 上限 125、单次 80/20 划分，Ridge / LightGBM / CNN / LSTM / Transformer，等权集成。
# v1 四子集平均测试 RMSE（真实 RUL 不截断）：LightGBM 20.91、集成 20.91、LSTM 21.13。
#
# ### v2 改了什么
# 1. **窗口长度按子集选**（30 / 40 / 50），**RUL 上限按子集选**（120–140），都只用**验证集**选，测试标签不参与任何选择。
# 2. **"像测试集一样"的验证指标**：官方测试集是把轨迹在某个随机时刻截断，然后用**不截断**的真实 RUL 评分。
#    v2 在验证发动机上模拟同样的截断：截断比例由**测试集序列长度**和**训练集寿命分布**推出（只用测试输入的长度，不用测试标签），
#    再用该时刻**不截断**的真实 RUL 计算 RMSE（记为 `val_testlike`）。窗口、上限和集成权重都按这个指标选。
#    同时也报告传统的"所有窗口 + 截断标签"验证 RMSE（`val_capped`）。
# 3. **新特征**：每台发动机自身的健康基线（前 15 个循环的均值）→ 健康指标 HI = EMA − 基线；EMA(0.1/0.3)；最近 10 个循环的斜率；
#    当前循环数（服役时间）；FD002/FD004 再加当前工况 one-hot 和历史工况占比。
# 4. **5 折按发动机交叉训练**：每个模型训练 5 次（每次 80% 发动机训练、20% 验证），测试预测取 5 折平均 → 所有训练发动机都被用上；
#    5 折的验证预测拼成完整的 out-of-fold (OOF) 预测，用来评估和定集成权重。
# 5. **验证加权集成**：在 OOF 的 `val_testlike` 样本上用 NNLS 求非负权重（归一化为和 = 1），包含 LightGBM；同时给出逆 RMSE 加权和等权作对照。
# 6. 删掉了 v1 中最慢、最弱的 Transformer，把时间留给 5 折训练。
#
# ### ⚠️ 运行前：先挂载数据集
# 右侧 **Add Input → Datasets** 搜索 **`behrad3d/nasa-cmaps`** 并添加。加速器选 **GPU T4 x2**。不需要联网（若缺 lightgbm 会尝试 pip 安装）。

# %% [markdown]
# ## 1. 环境与配置

# %%
import subprocess, sys, importlib
def _ensure(mod, pkg=None):
    try:
        importlib.import_module(mod); return True
    except ImportError:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg or mod])
            importlib.import_module(mod); return True
        except Exception as e:
            print(f"[warn] {pkg or mod} 不可用：{e}"); return False

HAS_LGB = _ensure("lightgbm")

import os, time, json, random, warnings, copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.optimize import nnls
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import torch
import torch.nn as nn
if HAS_LGB:
    import lightgbm as lgb

warnings.filterwarnings("ignore")
T_START = time.time()
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"PyTorch {torch.__version__} | device={DEVICE} | GPUs={torch.cuda.device_count()} | CPU cores={os.cpu_count()}")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

IS_KAGGLE = Path("/kaggle/working").exists()
OUT_DIR = Path("/kaggle/working") if IS_KAGGLE else Path(os.environ.get("OUT_DIR", "./outputs_v2"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# QUICK=1 只用于本地冒烟测试；Kaggle 上默认完整模式
QUICK = os.environ.get("QUICK", "0") == "1"
SUBSETS = os.environ.get("SUBSETS", "FD001,FD002,FD003,FD004").split(",")
NO_DEEP = os.environ.get("NO_DEEP", "0") == "1"         # 本地只跑 LightGBM 部分做方向检查时用
WIN_GRID = [30, 40] if QUICK else [30, 40, 50]           # 候选窗口长度
CAP_GRID = [125, 135] if QUICK else [120, 125, 130, 135, 140]   # 候选 RUL 上限
WIN_DEFAULT, CAP_DEFAULT = 30, 125                       # 先在 cap=125 下选窗口，再在选定窗口下选上限（坐标搜索）
N_FOLDS = 2 if QUICK else 5
T_MIN = 15                 # 每台发动机从第 15 个循环起生成窗口（健康基线需要 15 个循环；测试集最短 19）
BASE_N = 15                # 健康基线 = 前 15 个循环的均值
K_TESTLIKE = 10            # 每台验证发动机模拟 10 个"测试式"截断点
CAP_EVAL = 125             # RMSE_capped 统一用 125 截断真实 RUL（与 v1 口径一致）
MAX_EPOCHS = int(os.environ.get("EPOCHS", 2 if QUICK else 60))
PATIENCE = 2 if QUICK else 10
BATCH = 512
LR = 1e-3
LGB_TREES = 120 if QUICK else 3000
DEEP_MODELS = [] if NO_DEEP else ["cnn", "lstm"]
QUICK_UNITS = 40           # QUICK 模式每个子集只用前 40 台训练发动机
print(f"QUICK={QUICK} WIN_GRID={WIN_GRID} CAP_GRID={CAP_GRID} N_FOLDS={N_FOLDS} MAX_EPOCHS={MAX_EPOCHS} "
      f"DEEP={DEEP_MODELS} OUT_DIR={OUT_DIR}")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def elapsed():
    return f"{(time.time() - T_START) / 60:.1f} min"

# v1 在 Kaggle 上的真实结果（kaggle_outputs/results.json），用于对比，直接写死
V1_RMSE = {
    "FD001": {"ridge": 17.176, "lgbm": 13.856, "cnn": 15.722, "lstm": 16.151, "transformer": 15.687, "ensemble": 15.288},
    "FD002": {"ridge": 29.19, "lgbm": 26.936, "cnn": 27.015, "lstm": 26.92, "transformer": 27.374, "ensemble": 26.693},
    "FD003": {"ridge": 17.62, "lgbm": 15.599, "cnn": 15.653, "lstm": 15.006, "transformer": 16.783, "ensemble": 15.137},
    "FD004": {"ridge": 30.116, "lgbm": 27.246, "cnn": 27.08, "lstm": 26.454, "transformer": 27.128, "ensemble": 26.533},
}
V1_RMSE_CAPPED = {
    "FD001": {"ridge": 15.817, "lgbm": 12.712, "cnn": 14.417, "lstm": 14.853, "transformer": 14.335, "ensemble": 13.916},
    "FD002": {"ridge": 16.946, "lgbm": 14.092, "cnn": 14.49, "lstm": 14.298, "transformer": 15.292, "ensemble": 13.928},
    "FD003": {"ridge": 15.706, "lgbm": 13.921, "cnn": 13.845, "lstm": 13.741, "transformer": 15.495, "ensemble": 13.615},
    "FD004": {"ridge": 19.109, "lgbm": 14.987, "cnn": 15.628, "lstm": 14.648, "transformer": 16.048, "ensemble": 14.824},
}
V1_SCORE = {
    "FD001": {"lgbm": 299.4, "ensemble": 392.7}, "FD002": {"lgbm": 8088.6, "ensemble": 8520.1},
    "FD003": {"lgbm": 387.9, "ensemble": 413.7}, "FD004": {"lgbm": 5219.1, "ensemble": 4382.5},
}

# %% [markdown]
# ## 2. 读取数据、工况聚类、常值传感器

# %%
COLS = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
SENSORS = [f"s{i}" for i in range(1, 22)]
SETTINGS = ["set1", "set2", "set3"]
MULTI_COND = ("FD002", "FD004")
N_COND = 6

def find_data_dir():
    bases = [os.environ.get("CMAPSS_ROOT"), "/kaggle/input", "./data", "../input", "."]
    for b in bases:
        if not b or not Path(b).exists():
            continue
        hits = sorted(Path(b).rglob("train_FD001.txt"), key=lambda p: (len(p.parts), str(p)))
        for h in hits:
            d = h.parent
            if all((d / f"{k}_{s}.txt").exists() for s in SUBSETS for k in ["train", "test", "RUL"]):
                return d
    raise FileNotFoundError("没找到 C-MAPSS 数据：请在右侧 Add Input 里添加数据集 behrad3d/nasa-cmaps")

DATA_DIR = find_data_dir()
print("数据目录:", DATA_DIR)

def read_txt(p):
    df = pd.read_csv(p, sep=r"\s+", header=None).iloc[:, :26]
    df.columns = COLS
    return df

DATA = {}
for s in SUBSETS:
    tr = read_txt(DATA_DIR / f"train_{s}.txt")
    te = read_txt(DATA_DIR / f"test_{s}.txt")
    rul = pd.read_csv(DATA_DIR / f"RUL_{s}.txt", sep=r"\s+", header=None).iloc[:, 0].values.astype(float)
    if QUICK:
        tr = tr[tr["unit"] <= QUICK_UNITS].reset_index(drop=True)
    tr["RUL_raw"] = (tr.groupby("unit")["cycle"].transform("max") - tr["cycle"]).astype(float)
    assert te["unit"].nunique() == len(rul)
    if s in MULTI_COND:
        km = KMeans(n_clusters=N_COND, n_init=10, random_state=0).fit(tr[SETTINGS].values)
        tr["cond"] = km.labels_; te["cond"] = km.predict(te[SETTINGS].values)
    else:
        tr["cond"] = 0; te["cond"] = 0
    DATA[s] = dict(train=tr, test=te, rul=rul, test_len=te.groupby("unit")["cycle"].max().values,
                   train_life=tr.groupby("unit")["cycle"].max().values)
    print(f"{s}: train {tr['unit'].nunique()} 台 / test {te['unit'].nunique()} 台，测试序列长度 "
          f"{DATA[s]['test_len'].min()}–{DATA[s]['test_len'].max()}")

CONST = {}
for s in SUBSETS:
    tr = DATA[s]["train"]
    CONST[s] = [c for c in SENSORS if tr.groupby("cond")[c].nunique().mean() <= 4]
DROP = sorted(set().union(*CONST.values()), key=lambda x: int(x[1:]))
FEATS = [c for c in SENSORS if c not in DROP]
NF = len(FEATS)
print("剔除常值传感器:", DROP, "| 保留", NF, "个")

# %% [markdown]
# ## 3. 预处理与特征
# - 工况内 z-score（参数只在当前折的训练发动机上拟合）。
# - 每台发动机的**因果**序列特征（只用到当前循环为止的数据）：EMA(0.1)、EMA(0.3)、健康基线（前 15 个循环均值）、HI = EMA(0.1) − 基线。
# - 窗口：每台发动机在第 15 个循环之后的**每一个循环**都生成一个以它结尾的窗口；不够窗口长度时在前面用第一行补齐（与测试集处理一致）。
# - 深度模型输入通道：14 个归一化传感器 + 14 个 HI + 循环数/200（共 29 通道）。
# - LightGBM / Ridge 特征：窗口内 最后值/均值/标准差/最小/最大/全窗斜率/近 10 循环斜率，EMA0.1、EMA0.3、HI 的当前值，循环数；
#   FD002/FD004 额外加当前工况 one-hot 和历史工况占比。

# %%
def fit_norm(df):
    return {c: (g[FEATS].mean().values, g[FEATS].std().values + 1e-8) for c, g in df.groupby("cond")}

def apply_norm(df, stats):
    X = df[FEATS].values.astype(np.float32).copy()
    for c, (m, sd) in stats.items():
        idx = df["cond"].values == c
        X[idx] = (X[idx] - m) / sd
    return X

def causal_series(df, X):
    """返回 ema01, ema03, hi（都与 X 同形状），按发动机因果计算。"""
    ema1 = np.empty_like(X); ema3 = np.empty_like(X); hi = np.empty_like(X)
    for u, idx in df.groupby("unit").indices.items():
        xu = pd.DataFrame(X[idx])
        e1 = xu.ewm(alpha=0.1, adjust=True).mean().values
        e3 = xu.ewm(alpha=0.3, adjust=True).mean().values
        n = np.arange(1, len(idx) + 1)[:, None]
        base = np.cumsum(X[idx], 0) / n                          # 前 t 个循环的均值（t ≤ 15）
        base[BASE_N:] = base[BASE_N - 1]                         # 第 15 个循环之后固定为前 15 个循环的均值
        ema1[idx], ema3[idx], hi[idx] = e1, e3, e1 - base
    return ema1, ema3, hi


def build_windows(df, deep_in, W, last_only=False, t_min=T_MIN):
    """deep_in: (N, C)。返回 X3 (n, W, C)、行号 rows（窗口最后一行在 df 中的位置）。"""
    xs, rows = [], []
    for u, idx in df.groupby("unit").indices.items():
        L = len(idx)
        pad = max(0, W - 1)
        idx_p = np.concatenate([np.repeat(idx[:1], pad), idx])           # 前面补第一行
        sw = np.lib.stride_tricks.sliding_window_view(idx_p, W)          # 第 j 行 = 以第 j 个循环结尾的窗口
        ends = np.arange(L)
        if last_only:
            sel = ends[-1:]
        else:
            sel = ends[min(t_min - 1, L - 1):]
        xs.append(sw[sel]); rows.append(idx[sel])
    win_rows = np.concatenate(xs)
    return deep_in[win_rows].astype(np.float32), np.concatenate(rows)

_SLOPE_CACHE = {}
def _slope_w(n):
    if n not in _SLOPE_CACHE:
        t = np.arange(n, dtype=np.float32); t = t - t.mean(); _SLOPE_CACHE[n] = t / (t ** 2).sum()
    return _SLOPE_CACHE[n]

def tab_features(X3, rows, ema1, ema3, hi, df, multi):
    S = X3[:, :, :NF]
    f = [S[:, -1], S.mean(1), S.std(1), S.min(1), S.max(1),
         np.einsum("nwf,w->nf", S, _slope_w(S.shape[1])), np.einsum("nwf,w->nf", S[:, -10:], _slope_w(10)),
         ema1[rows], ema3[rows], hi[rows], df["cycle"].values[rows, None].astype(np.float32)]
    if multi:
        cond = df["cond"].values
        oh = np.eye(N_COND, dtype=np.float32)[cond]
        frac = np.zeros_like(oh)
        for u, idx in df.groupby("unit").indices.items():
            frac[idx] = np.cumsum(oh[idx], 0) / np.arange(1, len(idx) + 1)[:, None]
        f += [oh[rows], frac[rows]]
    return np.concatenate(f, 1).astype(np.float32)

def tab_names(multi):
    n = []
    for k in ["last", "mean", "std", "min", "max", "slope", "slope10", "ema01", "ema03", "hi"]:
        n += [f"{c}_{k}" for c in FEATS]
    n += ["cycle"]
    if multi:
        n += [f"cond{i}_now" for i in range(N_COND)] + [f"cond{i}_frac" for i in range(N_COND)]
    return n

def prepare(s, tr_units, va_units, W, with_traj=False):
    """一折的全部数据：深度模型输入 + 表格特征 + 原始 RUL（截断在使用时再做）。"""
    tr = DATA[s]["train"]; te = DATA[s]["test"]; multi = s in MULTI_COND
    out = {}
    dtr = tr[tr["unit"].isin(tr_units)].reset_index(drop=True)
    stats = fit_norm(dtr)
    parts = [("tr", dtr), ("te", te)]
    if va_units is not None:
        parts.insert(1, ("va", tr[tr["unit"].isin(va_units)].reset_index(drop=True)))
    for name, d in parts:
        X = apply_norm(d, stats)
        e1, e3, hi = causal_series(d, X)
        deep_in = np.concatenate([X, hi, (d["cycle"].values[:, None] / 200.0).astype(np.float32)], 1)
        X3, rows = build_windows(d, deep_in, W, last_only=(name == "te"))
        out[f"X3_{name}"] = X3
        out[f"F_{name}"] = tab_features(X3, rows, e1, e3, hi, d, multi)
        if name != "te":
            out[f"r_{name}"] = d["RUL_raw"].values[rows].astype(np.float32)
            out[f"u_{name}"] = d["unit"].values[rows]; out[f"c_{name}"] = d["cycle"].values[rows]
        else:
            out["u_te"] = d["unit"].values[rows]
        if name == "te" and with_traj:
            X3j, rj = build_windows(d, deep_in, W, last_only=False)
            out["X3_tj"] = X3j; out["F_tj"] = tab_features(X3j, rj, e1, e3, hi, d, multi)
            out["u_tj"] = d["unit"].values[rj]; out["c_tj"] = d["cycle"].values[rj]
    return out

def testlike_idx(s, u_va, c_va, seed):
    """在验证窗口里挑"像测试集一样"的截断点（不用任何测试标签）。
    做法：随机取一台测试发动机的序列长度 t（测试输入本身就有），再从训练集寿命分布里抽一个 > t 的寿命 L'
    （即"这台测试发动机的寿命服从训练集寿命分布、且至少活过 t"），得到截断比例 f = t / L'；
    对寿命为 L 的验证发动机，在第 round(f·L) 个循环截断，用该时刻不截断的真实 RUL 评分。
    直接把测试长度套到验证发动机上会让长寿命发动机在很早就被截断，高估大 RUL 的比重，所以用比例。"""
    rng = np.random.RandomState(seed)
    tl = DATA[s]["test_len"]; lives = DATA[s]["train_life"]
    sel = []
    for u in np.unique(u_va):
        pos = np.where(u_va == u)[0]
        cyc = c_va[pos]; L = cyc.max()
        for _ in range(K_TESTLIKE):
            t = rng.choice(tl)
            cand = lives[lives > t]
            Lp = rng.choice(cand) if len(cand) else t + 1
            tt = int(np.clip(round(t / Lp * L), max(T_MIN, cyc.min()), L))
            sel.append(pos[np.searchsorted(cyc, tt)])
    return np.array(sel)

def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))

def phm08_score(y, p):
    d = np.asarray(p) - np.asarray(y)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))

def unit_folds(s, k):
    units = np.array(sorted(DATA[s]["train"]["unit"].unique()))
    rng = np.random.RandomState(0); rng.shuffle(units)
    return [set(f) for f in np.array_split(units, k)]

FOLDS = {s: unit_folds(s, N_FOLDS) for s in SUBSETS}

# %% [markdown]
# ## 4. LightGBM 模型与按验证集选窗口 / RUL 上限
# 只在第 0 折上做选择（训练 80% 发动机，验证 20%），坐标搜索：先在上限 125 下比较窗口 30/40/50，再在选中的窗口下比较上限。
# 选择指标 = `val_testlike`（模拟测试截断、真实 RUL 不截断）。

# %%
LGB_PARAMS = dict(n_estimators=LGB_TREES, learning_rate=0.05, num_leaves=31, min_child_samples=50, max_bin=127,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=0,
                  verbose=-1, n_jobs=os.cpu_count())

def fit_lgb(Ftr, ytr, Fva, yva):
    m = lgb.LGBMRegressor(**LGB_PARAMS)
    m.fit(Ftr, ytr, eval_set=[(Fva, yva)], eval_metric="rmse", callbacks=[lgb.early_stopping(100, verbose=False)])
    return m

SEL = {s: {"win": {}, "cap": {}} for s in SUBSETS}
CHOICE = {}
for s in SUBSETS:
    va_units = FOLDS[s][0]; tr_units = set().union(*FOLDS[s][1:])
    cache = {}
    def eval_cfg(W, cap):
        if W not in cache:
            cache[W] = prepare(s, tr_units, va_units, W)
        P = cache[W]
        idx = testlike_idx(s, P["u_va"], P["c_va"], seed=0)
        m = fit_lgb(P["F_tr"], np.minimum(P["r_tr"], cap), P["F_va"], np.minimum(P["r_va"], cap))
        pv = np.clip(m.predict(P["F_va"]), 0, None)
        return dict(val_testlike=rmse(P["r_va"][idx], pv[idx]), val_capped=rmse(np.minimum(P["r_va"], cap), pv),
                    best_iter=int(m.best_iteration_ or LGB_TREES))
    for W in WIN_GRID:
        SEL[s]["win"][W] = eval_cfg(W, CAP_DEFAULT)
        print(f"{s} 窗口 {W} cap {CAP_DEFAULT}: {SEL[s]['win'][W]}  ({elapsed()})")
    W_best = min(WIN_GRID, key=lambda w: SEL[s]["win"][w]["val_testlike"])
    for cap in CAP_GRID:
        SEL[s]["cap"][cap] = SEL[s]["win"][W_best] if cap == CAP_DEFAULT else eval_cfg(W_best, cap)
        print(f"{s} 窗口 {W_best} cap {cap}: {SEL[s]['cap'][cap]}  ({elapsed()})")
    cap_best = min(CAP_GRID, key=lambda c: SEL[s]["cap"][c]["val_testlike"])
    CHOICE[s] = dict(win=int(W_best), cap=int(cap_best))
    print(f"==> {s} 选中 窗口={W_best} RUL上限={cap_best}（按验证集 val_testlike）")
    del cache

# %% [markdown]
# ## 5. 5 折按发动机训练：Ridge、LightGBM、1D-CNN、LSTM
# 每折：训练 80% 发动机，验证 20%（早停 + OOF 预测）；测试预测为 5 折平均。深度模型目标缩放为 RUL/上限，输出再乘回去。

# %%
class CNN1D(nn.Module):
    def __init__(self, f, W, h=64, drop=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(f, h, 5, padding=2), nn.BatchNorm1d(h), nn.ReLU(),
            nn.Conv1d(h, h, 5, padding=2), nn.BatchNorm1d(h), nn.ReLU(),
            nn.Conv1d(h, h, 3, padding=1), nn.BatchNorm1d(h), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(h * W, 100), nn.ReLU(), nn.Linear(100, 1))
    def forward(self, x):
        return self.head(self.net(x.transpose(1, 2))).squeeze(-1)

class LSTMNet(nn.Module):
    def __init__(self, f, W, h=64, drop=0.2):
        super().__init__()
        self.lstm = nn.LSTM(f, h, num_layers=2, batch_first=True, dropout=drop)
        self.head = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))
    def forward(self, x):
        o, _ = self.lstm(x)
        return self.head(o[:, -1]).squeeze(-1)

MODEL_FN = {"cnn": CNN1D, "lstm": LSTMNet}

@torch.no_grad()
def predict(model, X, cap, bs=4096):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        if not torch.is_tensor(xb):
            xb = torch.tensor(xb, device=DEVICE)
        out.append(model(xb).float().cpu().numpy() * cap)
    return np.clip(np.concatenate(out), 0, None) if out else np.zeros(0)

def train_deep(name, P, cap, seed):
    set_seed(seed)
    Xtr = torch.tensor(P["X3_tr"], device=DEVICE)
    ytr = torch.tensor(np.minimum(P["r_tr"], cap) / cap, device=DEVICE)
    Xva = torch.tensor(P["X3_va"], device=DEVICE); yva = np.minimum(P["r_va"], cap)
    model = MODEL_FN[name](Xtr.shape[2], Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    lossf = nn.MSELoss()
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad, hist = 1e9, None, 0, {"train": [], "val": []}
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g).to(DEVICE)
        tot, n = 0.0, 0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(Xtr[b]), ytr[b]); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.item() * len(b); n += len(b)
        v = rmse(yva, predict(model, Xva, cap))
        hist["train"].append(float(np.sqrt(tot / n)) * cap); hist["val"].append(v)
        sched.step(v)
        if v < best - 1e-3:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    del Xtr, ytr, Xva
    return model, hist

BASE_MODELS = ["ridge"] + (["lgbm"] if HAS_LGB else []) + DEEP_MODELS
OOF, TEST, TRAJ, CURVES, FIT_TIME, IMP, OOF_META, TEST_META = ({s: {} for s in SUBSETS} for _ in range(8))
for s in SUBSETS:
    W, cap = CHOICE[s]["win"], CHOICE[s]["cap"]
    n_units = DATA[s]["train"]["unit"].nunique()
    oof = {k: [] for k in BASE_MODELS}; te_p = {k: [] for k in BASE_MODELS}; tj_p = {k: [] for k in BASE_MODELS}
    meta = {"r": [], "u": [], "c": [], "fold": [], "tl": []}
    FIT_TIME[s] = {k: 0.0 for k in BASE_MODELS}
    for fi in range(N_FOLDS):
        va_units = FOLDS[s][fi]; tr_units = set().union(*[FOLDS[s][j] for j in range(N_FOLDS) if j != fi])
        P = prepare(s, tr_units, va_units, W, with_traj=True)
        ytr_c = np.minimum(P["r_tr"], cap); yva_c = np.minimum(P["r_va"], cap)
        tl = np.zeros(len(P["r_va"]), bool); tl[testlike_idx(s, P["u_va"], P["c_va"], seed=100 + fi)] = True
        meta["r"].append(P["r_va"]); meta["u"].append(P["u_va"]); meta["c"].append(P["c_va"])
        meta["fold"].append(np.full(len(P["r_va"]), fi)); meta["tl"].append(tl)
        # Ridge
        t0 = time.time()
        rg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(P["F_tr"], ytr_c)
        for d, X in [(oof, P["F_va"]), (te_p, P["F_te"]), (tj_p, P["F_tj"])]:
            d["ridge"].append(np.clip(rg.predict(X), 0, cap * 1.1))
        FIT_TIME[s]["ridge"] += time.time() - t0
        # LightGBM
        if HAS_LGB:
            t0 = time.time()
            m = fit_lgb(P["F_tr"], ytr_c, P["F_va"], yva_c)
            for d, X in [(oof, P["F_va"]), (te_p, P["F_te"]), (tj_p, P["F_tj"])]:
                d["lgbm"].append(np.clip(m.predict(X), 0, None))
            FIT_TIME[s]["lgbm"] += time.time() - t0
            IMP[s][fi] = m.booster_.feature_importance("gain")
        # 深度模型
        for name in DEEP_MODELS:
            t0 = time.time()
            model, hist = train_deep(name, P, cap, seed=fi)
            oof[name].append(predict(model, P["X3_va"], cap)); te_p[name].append(predict(model, P["X3_te"], cap))
            tj_p[name].append(predict(model, P["X3_tj"], cap))
            if fi == 0:
                CURVES[s][name] = hist
            FIT_TIME[s][name] += time.time() - t0
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        msg = "  ".join(f"{k} {rmse(P['r_va'][tl], oof[k][-1][tl]):.2f}" for k in BASE_MODELS)
        print(f"{s} fold {fi} (W={W}, cap={cap}) val_testlike: {msg}  ({elapsed()})")
        if fi == 0:
            TEST_META[s] = dict(u_te=P["u_te"], u_tj=P["u_tj"], c_tj=P["c_tj"])
        del P
    OOF_META[s] = {k: np.concatenate(v) for k, v in meta.items()}
    OOF[s] = {k: np.concatenate(v) for k, v in oof.items()}
    TEST[s] = {k: np.mean(v, 0) for k, v in te_p.items()}
    TRAJ[s] = {k: np.mean(v, 0) for k, v in tj_p.items()}
    yte = DATA[s]["rul"]; assert len(yte) == len(TEST[s]["ridge"])
    print(f"{s} 5 折完成：" + "  ".join(f"{k} OOF_testlike={rmse(OOF_META[s]['r'][OOF_META[s]['tl']], OOF[s][k][OOF_META[s]['tl']]):.2f}"
                                          for k in BASE_MODELS) + f"  ({elapsed()})")

# %% [markdown]
# ## 6. 验证加权集成（只用 OOF 验证预测定权重）
# - `ens_nnls`（v2 主集成，事先定好）：在 OOF 的测试式截断样本上做 NNLS，权重非负并归一化为和 = 1。
# - `ens_inv`：按 OOF val_testlike RMSE 的倒数平方加权；`ens_equal`：LightGBM + 深度模型等权（与 v1 思路相近）。
# - `selected`：每个子集按 OOF val_testlike 从全部候选中选最好的一个（同样不看测试）。

# %%
WEIGHTS = {}
for s in SUBSETS:
    M = OOF_META[s]; tl = M["tl"]; y = M["r"][tl]
    cand = [k for k in BASE_MODELS]
    A = np.stack([OOF[s][k][tl] for k in cand], 1)
    w, _ = nnls(A, y); w = w / w.sum() if w.sum() > 0 else np.full(len(cand), 1 / len(cand))
    inv = np.array([1 / rmse(y, OOF[s][k][tl]) ** 2 for k in cand]); inv = inv / inv.sum()
    eq_models = [k for k in cand if k != "ridge"] or cand
    WEIGHTS[s] = dict(nnls=dict(zip(cand, w.round(4).tolist())), inv=dict(zip(cand, inv.round(4).tolist())), equal=eq_models)
    for D in (OOF[s], TEST[s], TRAJ[s]):
        D["ens_nnls"] = sum(w[i] * D[k] for i, k in enumerate(cand))
        D["ens_inv"] = sum(inv[i] * D[k] for i, k in enumerate(cand))
        D["ens_equal"] = np.mean([D[k] for k in eq_models], 0)
    print(f"{s} NNLS 权重: {WEIGHTS[s]['nnls']}")

ALL_MODELS = BASE_MODELS + ["ens_nnls", "ens_inv", "ens_equal"]
VAL = {s: {k: dict(val_testlike=rmse(OOF_META[s]["r"][OOF_META[s]["tl"]], OOF[s][k][OOF_META[s]["tl"]]),
                   val_capped=rmse(np.minimum(OOF_META[s]["r"], CHOICE[s]["cap"]), OOF[s][k]))
           for k in ALL_MODELS} for s in SUBSETS}
SELECTED = {s: min(ALL_MODELS, key=lambda k: VAL[s][k]["val_testlike"]) for s in SUBSETS}
for s in SUBSETS:
    OOF[s]["selected"] = OOF[s][SELECTED[s]]; TEST[s]["selected"] = TEST[s][SELECTED[s]]; TRAJ[s]["selected"] = TRAJ[s][SELECTED[s]]
    VAL[s]["selected"] = VAL[s][SELECTED[s]]
ALL_MODELS = ALL_MODELS + ["selected"]
print("按验证集选出的模型:", SELECTED)
val_tbl = pd.DataFrame({s: {k: VAL[s][k]["val_testlike"] for k in ALL_MODELS} for s in SUBSETS})
val_tbl["mean"] = val_tbl.mean(1)
print("OOF 验证 RMSE（测试式截断，真实 RUL 不截断）：\n", val_tbl.round(2).to_string())

# %% [markdown]
# ## 7. 测试集结果（官方 test + RUL 文件，每台发动机最后一个窗口）
# 以下是**最后一步**才看的测试成绩；所有选择（窗口、上限、权重、`selected`）在这之前都已固定。

# %%
rows = []
for s in SUBSETS:
    y = DATA[s]["rul"]
    for k in ALL_MODELS:
        p = TEST[s][k]
        rows.append(dict(subset=s, model=k, rmse=rmse(y, p), rmse_capped=rmse(np.minimum(y, CAP_EVAL), p),
                         score=phm08_score(y, p), mae=float(np.mean(np.abs(y - p))),
                         val_testlike=VAL[s][k]["val_testlike"], val_capped=VAL[s][k]["val_capped"],
                         fit_time_s=FIT_TIME[s].get(k, 0.0)))
res_df = pd.DataFrame(rows)
def piv(col):
    t = res_df.pivot(index="model", columns="subset", values=col).loc[ALL_MODELS][SUBSETS]
    t["mean"] = t.mean(1); return t
tbl, tbl_c, tbl_s = piv("rmse"), piv("rmse_capped"), piv("score")
print("测试 RMSE（真实 RUL 不截断）：\n", tbl.round(2).to_string())
print("\n测试 RMSE_capped（真实 RUL 截断到 125，与 v1 同口径）：\n", tbl_c.round(2).to_string())
print("\nPHM08 Score：\n", tbl_s.round(0).to_string())
CAP_FLOOR = {s: rmse(DATA[s]["rul"], np.minimum(DATA[s]["rul"], CHOICE[s]["cap"])) for s in SUBSETS}
print("\n各子集选中的上限导致的不截断 RMSE 下限:", {k: round(v, 2) for k, v in CAP_FLOOR.items()})

v1_best = {s: min(V1_RMSE[s].values()) for s in SUBSETS}
cmp = pd.DataFrame({
    "v1 lgbm": {s: V1_RMSE[s]["lgbm"] for s in SUBSETS},
    "v1 ensemble": {s: V1_RMSE[s]["ensemble"] for s in SUBSETS},
    "v1 best-on-test (hindsight)": v1_best,
    "v2 lgbm": {s: tbl.loc["lgbm", s] for s in SUBSETS} if HAS_LGB else {},
    "v2 ens_nnls": {s: tbl.loc["ens_nnls", s] for s in SUBSETS},
    "v2 selected (by val)": {s: tbl.loc["selected", s] for s in SUBSETS},
}).T[SUBSETS]
cmp["mean"] = cmp.mean(1)
print("\nv1 vs v2 测试 RMSE（不截断）：\n", cmp.round(2).to_string())

# %% [markdown]
# ## 8. 图

# %%
# 8.1 v1 vs v2
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
x = np.arange(len(SUBSETS) + 1)
labels = SUBSETS + ["mean"]
bars = [("v1 lgbm", lambda s: V1_RMSE[s]["lgbm"], lambda s: V1_RMSE_CAPPED[s]["lgbm"]),
        ("v1 ensemble", lambda s: V1_RMSE[s]["ensemble"], lambda s: V1_RMSE_CAPPED[s]["ensemble"])]
if HAS_LGB:
    bars.append(("v2 lgbm", lambda s: tbl.loc["lgbm", s], lambda s: tbl_c.loc["lgbm", s]))
bars += [("v2 ens_nnls", lambda s: tbl.loc["ens_nnls", s], lambda s: tbl_c.loc["ens_nnls", s]),
         ("v2 selected (by val)", lambda s: tbl.loc["selected", s], lambda s: tbl_c.loc["selected", s])]
w = 0.8 / len(bars)
for ax, which, title in [(axes[0], 1, "Test RMSE, true RUL uncapped"), (axes[1], 2, f"Test RMSE_capped (true RUL capped at {CAP_EVAL})")]:
    for i, b in enumerate(bars):
        vals = [b[which](s) for s in SUBSETS]; vals.append(np.mean(vals))
        h = ax.bar(x + i * w, vals, w, label=b[0], color=(["#bbbbbb", "#888888", "tab:blue", "tab:orange", "tab:green"] * 2)[i])
        for xx, vv in zip(x + i * w, vals):
            ax.text(xx, vv + 0.2, f"{vv:.1f}", ha="center", fontsize=6, rotation=90)
    ax.set_xticks(x + 0.4 - w / 2); ax.set_xticklabels(labels); ax.set_ylabel("RMSE (cycles)"); ax.set_title(title); ax.legend(fontsize=7)
fig.suptitle("C-MAPSS: v1 (Kaggle run, hardcoded from results.json) vs v2" + ("  [QUICK smoke test]" if QUICK else ""))
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v1_vs_v2.png", dpi=130); plt.show()

# %%
# 8.2 验证集选择过程
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for s in SUBSETS:
    axes[0].plot(WIN_GRID, [SEL[s]["win"][w_]["val_testlike"] for w_ in WIN_GRID], "o-", label=s)
    axes[1].plot(CAP_GRID, [SEL[s]["cap"][c]["val_testlike"] for c in CAP_GRID], "o-", label=f"{s} (W={CHOICE[s]['win']})")
axes[0].set_xlabel("window length"); axes[0].set_ylabel("val_testlike RMSE (LightGBM, fold 0)"); axes[0].set_title(f"Window selection (cap={CAP_DEFAULT})")
axes[1].set_xlabel("RUL cap"); axes[1].set_title("RUL cap selection (at selected window)")
for a in axes: a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v2_val_selection.png", dpi=130); plt.show()

# %%
# 8.3 各模型测试 RMSE + 集成权重
fig, axes = plt.subplots(1, 2, figsize=(17, 5))
xs = np.arange(len(SUBSETS)); w = 0.8 / len(ALL_MODELS)
for i, k in enumerate(ALL_MODELS):
    axes[0].bar(xs + i * w, [tbl.loc[k, s] for s in SUBSETS], w, label=k)
axes[0].set_xticks(xs + 0.4 - w / 2); axes[0].set_xticklabels(SUBSETS); axes[0].set_ylabel("test RMSE (uncapped)")
axes[0].set_title("v2 test RMSE per model"); axes[0].legend(fontsize=7, ncol=2)
bottom = np.zeros(len(SUBSETS))
for k in BASE_MODELS:
    v = np.array([WEIGHTS[s]["nnls"][k] for s in SUBSETS])
    axes[1].bar(SUBSETS, v, bottom=bottom, label=k); bottom += v
axes[1].set_title("NNLS ensemble weights (fit on OOF validation only)"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v2_rmse_weights.png", dpi=130); plt.show()

# %%
# 8.4 预测 vs 真实（v2 主集成 ens_nnls）
fig, axes = plt.subplots(2, len(SUBSETS), figsize=(4.5 * len(SUBSETS), 8), squeeze=False)
for j, s in enumerate(SUBSETS):
    y, p = DATA[s]["rul"], TEST[s]["ens_nnls"]
    ax = axes[0, j]; ax.scatter(y, p, s=10, alpha=0.7); m = max(y.max(), p.max()) + 5
    ax.plot([0, m], [0, m], "k--", lw=1); ax.axhline(CHOICE[s]["cap"], color="gray", lw=0.6, ls=":")
    ax.set_title(f"{s} ens_nnls: RMSE {rmse(y, p):.2f}"); ax.set_xlabel("true RUL"); ax.set_ylabel("predicted")
    o = np.argsort(y); ax = axes[1, j]
    ax.plot(y[o], "k-", lw=1.5, label="true"); ax.plot(p[o], ".", ms=4, label="ens_nnls")
    ax.set_title(f"{s}: units sorted by true RUL (cap={CHOICE[s]['cap']})"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v2_pred_vs_true.png", dpi=130); plt.show()

# %%
# 8.5 测试发动机 RUL 轨迹
fig, axes = plt.subplots(2, len(SUBSETS), figsize=(4.5 * len(SUBSETS), 8), squeeze=False)
for j, s in enumerate(SUBSETS):
    Mt = TEST_META[s]; lens = dict(zip(Mt["u_te"], DATA[s]["test_len"]))
    for i, u in enumerate(sorted(lens, key=lambda u: -lens[u])[:2]):
        ax = axes[i, j]; mask = Mt["u_tj"] == u; cyc = Mt["c_tj"][mask]
        true_traj = DATA[s]["rul"][list(Mt["u_te"]).index(u)] + (lens[u] - cyc)
        ax.plot(cyc, true_traj, "k-", lw=1.5, label="true RUL")
        ax.plot(cyc, np.minimum(true_traj, CHOICE[s]["cap"]), "k:", lw=1, label=f"capped {CHOICE[s]['cap']}")
        for k in (["lgbm"] if HAS_LGB else []) + ["ens_nnls"]:
            ax.plot(cyc, TRAJ[s][k][mask], lw=1, label=k)
        ax.set_title(f"{s} test unit {u}"); ax.set_xlabel("cycle"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v2_rul_trajectories.png", dpi=130); plt.show()

# %%
# 8.6 LightGBM 特征重要性（gain，5 折平均）+ 深度模型训练曲线
ncol = max(len(SUBSETS), 1)
fig, axes = plt.subplots(1 + len(DEEP_MODELS), ncol, figsize=(4.8 * ncol, 4.2 * (1 + len(DEEP_MODELS))), squeeze=False)
for j, s in enumerate(SUBSETS):
    ax = axes[0, j]
    if HAS_LGB and IMP[s]:
        imp = np.mean([v for v in IMP[s].values()], 0); names = tab_names(s in MULTI_COND)
        top = np.argsort(imp)[::-1][:15]
        ax.barh([names[t] for t in top][::-1], (imp[top] / imp.sum())[::-1]); ax.set_title(f"{s} LightGBM gain share (top 15)")
        ax.tick_params(axis="y", labelsize=7)
    for i, k in enumerate(DEEP_MODELS):
        h = CURVES[s].get(k); ax = axes[1 + i, j]
        if h:
            ax.plot(h["train"], label="train"); ax.plot(h["val"], label="val (capped)")
            ax.set_title(f"{s} {k} fold 0"); ax.set_xlabel("epoch"); ax.set_ylim(0, 60); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_v2_importance_curves.png", dpi=120); plt.show()

# %% [markdown]
# ## 9. 保存结果

# %%
pred_rows = []
for s in SUBSETS:
    for i, u in enumerate(TEST_META[s]["u_te"]):
        r = dict(subset=s, unit=int(u), last_cycle=int(DATA[s]["test_len"][i]), true_rul=float(DATA[s]["rul"][i]),
                 window=CHOICE[s]["win"], rul_cap=CHOICE[s]["cap"])
        for k in ALL_MODELS:
            r[f"pred_{k}"] = round(float(TEST[s][k][i]), 2)
        pred_rows.append(r)
pd.DataFrame(pred_rows).to_csv(OUT_DIR / "predictions_v2.csv", index=False)

RUNTIME = round((time.time() - T_START) / 60, 2)
out = dict(
    version="v2", quick_mode=QUICK, device=str(DEVICE), data_dir=str(DATA_DIR), runtime_min=RUNTIME,
    win_grid=WIN_GRID, cap_grid=CAP_GRID, choice=CHOICE, selection=SEL, n_folds=N_FOLDS, t_min=T_MIN,
    base_n=BASE_N, k_testlike=K_TESTLIKE, cap_eval=CAP_EVAL, max_epochs=MAX_EPOCHS, patience=PATIENCE,
    dropped_sensors=DROP, features=FEATS, lgb_params=LGB_PARAMS, models=ALL_MODELS, selected_by_val=SELECTED,
    ensemble_weights=WEIGHTS,
    test_rmse=tbl.round(3).to_dict(), test_rmse_capped=tbl_c.round(3).to_dict(), test_score=tbl_s.round(1).to_dict(),
    val_testlike_rmse=val_tbl.round(3).to_dict(), per_row=rows, cap_floor_rmse=CAP_FLOOR,
    v1_test_rmse=V1_RMSE, v1_test_rmse_capped=V1_RMSE_CAPPED, v1_vs_v2=cmp.round(3).to_dict(),
    notes=["All choices (window, cap, ensemble weights, 'selected') use validation/OOF data only; test labels used only for final reporting.",
           "val_testlike: truncation fraction f = t/L', t = a random TEST sequence length (inputs only), L' = a TRAIN life > t; validation engine of life L is cut at f*L; target is uncapped true RUL. No test labels used.",
           "rmse_capped uses true RUL capped at 125 for all subsets (same as v1)."],
)
with open(OUT_DIR / "results_v2.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=float)

def fmt(t, d=2):
    return t.round(d).to_string()
mean_v1_lgbm = float(np.mean([V1_RMSE[s]["lgbm"] for s in SUBSETS]))
mean_v2_main = tbl.loc["ens_nnls", "mean"]; mean_v2_sel = tbl.loc["selected", "mean"]
L = [f"C-MAPSS RUL 预测 v2 结果（{'QUICK 冒烟测试，数字无意义' if QUICK else '完整模式'}），设备 {DEVICE}，总耗时 {RUNTIME} 分钟", ""]
L.append("一、按验证集做的选择（测试标签未参与）：")
for s in SUBSETS:
    L.append(f"  {s}: 窗口 {CHOICE[s]['win']}，RUL 上限 {CHOICE[s]['cap']}，验证集选出的模型 {SELECTED[s]}，NNLS 权重 {WEIGHTS[s]['nnls']}")
L.append("")
L.append("二、OOF 验证 RMSE（测试式截断，真实 RUL 不截断）："); L.append(fmt(val_tbl)); L.append("")
L.append("三、测试 RMSE（官方 RUL 文件，真实 RUL 不截断）："); L.append(fmt(tbl)); L.append("")
L.append(f"四、测试 RMSE_capped（真实 RUL 截断到 {CAP_EVAL}，与 v1 同口径）："); L.append(fmt(tbl_c)); L.append("")
L.append("五、PHM08 Score（越小越好）："); L.append(fmt(tbl_s, 0)); L.append("")
L.append("六、v1 vs v2（测试 RMSE，不截断）："); L.append(fmt(cmp)); L.append("")
d = mean_v2_main - mean_v1_lgbm
L.append(f"结论：v2 主集成 ens_nnls 在 {len(SUBSETS)} 个子集上平均 {mean_v2_main:.2f}，v1 平均最好的 LightGBM 在同样子集上平均 {mean_v1_lgbm:.2f}，"
         + (f"降低 {-d:.2f}。" if d < 0 else f"没有降低（高 {d:.2f}）。")
         + f" 按验证集选模型的结果平均 {mean_v2_sel:.2f}。")
L.append("")
L.append("说明：")
L.append("- 窗口和上限只在第 0 折验证集上用 LightGBM 做坐标搜索（先窗口、后上限），深度模型沿用同一组设置。")
L.append("- val_testlike：截断比例 f = t / L'，t 是随机一台测试发动机的序列长度（测试输入本身就有，没有用测试标签），L' 是训练集中大于 t 的随机寿命；"
         "验证发动机在 f×寿命 处截断，并用不截断的真实 RUL 评分，所以它和官方测试指标的口径一致；如果选出的上限高于 125，说明在不截断评分下敢预测更大的 RUL 更有利。")
L.append(f"- RMSE_capped 一律用 {CAP_EVAL} 截断真实 RUL，便于和 v1、文献对照；上限选得更高的子集在这个口径下可能略吃亏。")
L.append("- 上限越高，模型越敢预测大的 RUL，PHM08 评分（对晚预测惩罚更重）可能变差，需要结合两个指标看。")
L.append("- LightGBM 早停用的是该折验证集，OOF 验证分数因此略偏乐观；测试分数不受影响。")
L.append("- 5 折测试预测取平均，所有训练发动机都参与了训练；集成权重只在 OOF 验证预测上拟合。")
L.append(f"- 选中上限下的不截断 RMSE 理论下限：" + ", ".join(f"{k} {v:.2f}" for k, v in CAP_FLOOR.items()))
(OUT_DIR / "discussion_v2.txt").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
print("\n输出文件:", sorted(p.name for p in OUT_DIR.iterdir()))
