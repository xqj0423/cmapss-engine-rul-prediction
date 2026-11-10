# %% [markdown]
# # NASA C-MAPSS 涡扇发动机剩余寿命 (RUL) 预测：工况归一化 + 滑动窗口 + LightGBM / 1D-CNN / LSTM / Transformer
#
# **问题**：每台发动机从健康运行到失效，记录 21 个传感器 + 3 个运行设置。测试集的轨迹在失效前某个时刻被截断，要预测**还剩多少个循环（cycle）会失效**。
# 这是航空发动机预测性维护 (PHM) 的经典基准数据集（NASA Ames，Saxena et al., PHM08）。
#
# | 子集 | 训练发动机 | 测试发动机 | 工况 | 故障模式 |
# |------|-----------|-----------|------|----------|
# | FD001 | 100 | 100 | 1（海平面） | 1（高压压气机 HPC 退化） |
# | FD002 | 260 | 259 | 6 | 1（HPC） |
# | FD003 | 100 | 100 | 1 | 2（HPC + 风扇） |
# | FD004 | 249 | 248 | 6 | 2（HPC + 风扇） |
#
# ### 方法
# 1. **分段线性 RUL 标签**：早期发动机是健康的，RUL 很难区分，所以把训练标签截断在 125（RUL = min(失效循环 − 当前循环, 125)），这是文献中的常用做法。
# 2. **工况归一化**：FD002/FD004 有 6 种运行工况，传感器读数主要受工况而不是退化影响。用 KMeans 对 3 个运行设置聚成 6 类，**每个工况单独做 z-score**。
# 3. **去掉常值传感器**：每个工况内几乎不变的传感器（通常为 s1、s5、s6、s10、s16、s18、s19）不含退化信息，自动剔除，保留 14 个。
# 4. **滑动窗口**：窗口长度 30 个循环；测试发动机不足 30 个循环的，用第一行在前面补齐。
# 5. **模型**：Ridge / LightGBM（窗口统计特征）作基线；GPU 上训练 1D-CNN、LSTM、小型 Transformer（PyTorch，固定随机种子，多种子取平均），以及深度模型的平均集成。
# 6. **无泄漏评估**：按**发动机编号**划分训练/验证（80/20），验证集只用于早停；归一化参数只在训练部分拟合。**测试集只用官方 test_FD00x + RUL_FD00x，每台发动机取最后一个窗口。**
# 7. **指标**：RMSE 和 PHM08 非对称评分（晚预测——预测的 RUL 比实际长——惩罚更重，因为会导致发动机在维修前失效）。
#
# ### ⚠️ 运行前：先挂载数据集
# 右侧 **Add Input → Datasets** 搜索 **`behrad3d/nasa-cmaps`**（NASA Turbofan Jet Engine Data Set）并添加。加速器选 **GPU T4 x2**。不需要联网。
# 代码会在 `/kaggle/input` 下递归查找 `train_FD001.txt`，目录结构不同也能找到。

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
OUT_DIR = Path("/kaggle/working") if IS_KAGGLE else Path("./outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# QUICK=1 只用于本地冒烟测试（极少 epoch、1 个种子）；Kaggle 上默认是完整模式
QUICK = os.environ.get("QUICK", "0") == "1"
SUBSETS = os.environ.get("SUBSETS", "FD001,FD002,FD003,FD004").split(",")   # 本地调试可只跑部分子集
WIN = 30            # 滑动窗口长度
RUL_CAP = 125       # 分段线性 RUL 上限
VAL_FRAC = 0.2      # 按发动机划分的验证比例
MAX_EPOCHS = int(os.environ.get("EPOCHS", 3 if QUICK else 60))
PATIENCE = 2 if QUICK else 10
SEEDS = [0] if QUICK else [0, 1, 2]
BATCH = 512
LR = 1e-3
DEEP_MODELS = ["cnn", "lstm", "transformer"]
print(f"QUICK={QUICK} WIN={WIN} RUL_CAP={RUL_CAP} MAX_EPOCHS={MAX_EPOCHS} PATIENCE={PATIENCE} SEEDS={SEEDS} OUT_DIR={OUT_DIR}")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# %% [markdown]
# ## 2. 读取数据（4 个子集）

# %%
COLS = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
SENSORS = [f"s{i}" for i in range(1, 22)]
SETTINGS = ["set1", "set2", "set3"]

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
    df = pd.read_csv(p, sep=r"\s+", header=None)
    df = df.iloc[:, :26]
    df.columns = COLS
    return df

DATA = {}
for s in SUBSETS:
    tr = read_txt(DATA_DIR / f"train_{s}.txt")
    te = read_txt(DATA_DIR / f"test_{s}.txt")
    rul = pd.read_csv(DATA_DIR / f"RUL_{s}.txt", sep=r"\s+", header=None).iloc[:, 0].values.astype(float)
    # 训练集：RUL = 该发动机最大循环 − 当前循环
    tr["RUL_raw"] = tr.groupby("unit")["cycle"].transform("max") - tr["cycle"]
    tr["RUL"] = tr["RUL_raw"].clip(upper=RUL_CAP)
    assert te["unit"].nunique() == len(rul), (s, te["unit"].nunique(), len(rul))
    DATA[s] = dict(train=tr, test=te, rul=rul)
    lens = tr.groupby("unit")["cycle"].max()
    tl = te.groupby("unit")["cycle"].max()
    print(f"{s}: train {tr['unit'].nunique()} 台 / {len(tr)} 行 (寿命 {lens.min()}–{lens.max()})  "
          f"test {te['unit'].nunique()} 台 / {len(te)} 行 (长度 {tl.min()}–{tl.max()})  真实RUL {rul.min():.0f}–{rul.max():.0f}")

# %% [markdown]
# ## 3. 工况聚类、常值传感器、探索性分析 (EDA)

# %%
def condition_labels(s):
    """FD002/FD004：KMeans 把 3 个运行设置聚成 6 类工况；FD001/FD003 只有 1 种工况。"""
    tr, te = DATA[s]["train"], DATA[s]["test"]
    if s in ("FD002", "FD004"):
        km = KMeans(n_clusters=6, n_init=10, random_state=0).fit(tr[SETTINGS].values)
        tr["cond"] = km.labels_
        te["cond"] = km.predict(te[SETTINGS].values)
    else:
        tr["cond"] = 0; te["cond"] = 0

def constant_sensors(s):
    """在每个工况内，平均唯一值个数 ≤ 4 的传感器视为常值（无退化信息）。"""
    tr = DATA[s]["train"]
    const = []
    for c in SENSORS:
        nu = tr.groupby("cond")[c].nunique().mean()
        if nu <= 4:
            const.append(c)
    return const

CONST = {}
for s in SUBSETS:
    condition_labels(s)
    CONST[s] = constant_sensors(s)
    print(f"{s}: 工况数 {DATA[s]['train']['cond'].nunique()}  常值传感器 {CONST[s]}")
# 所有子集统一用同一组传感器（取各子集常值传感器的并集剔除），便于比较
DROP = sorted(set().union(*CONST.values()), key=lambda x: int(x[1:]))
FEATS = [c for c in SENSORS if c not in DROP]
print("剔除:", DROP, "| 保留", len(FEATS), "个:", FEATS)

# %%
fig = plt.figure(figsize=(17, 10))
S1 = "FD001" if "FD001" in SUBSETS else SUBSETS[0]
S2 = "FD002" if "FD002" in SUBSETS else SUBSETS[-1]
# (a) FD001 部分传感器随 RUL 的变化
tr1 = DATA[S1]["train"]
show = ["s2", "s3", "s4", "s7", "s11", "s12", "s15", "s21"]
units = tr1["unit"].unique()[:12]
for k, c in enumerate(show):
    ax = fig.add_subplot(3, 4, k + 1)
    for u in units:
        d = tr1[tr1["unit"] == u]
        ax.plot(d["RUL_raw"], d[c], lw=0.7, alpha=0.8)
    ax.invert_xaxis(); ax.set_title(f"{S1} {c}"); ax.set_xlabel("RUL (cycles)")
# (b) 各传感器在工况内的标准差（常值传感器≈0）
ax = fig.add_subplot(3, 4, 9)
stds = tr1[SENSORS].std().values
ax.bar(range(21), stds + 1e-6, color=["tab:red" if c in DROP else "tab:blue" for c in SENSORS])
ax.set_yscale("log"); ax.set_xticks(range(21)); ax.set_xticklabels([c[1:] for c in SENSORS], fontsize=7)
ax.set_title(f"{S1} sensor std (red = dropped)")
# (c) FD002 运行设置聚类
ax = fig.add_subplot(3, 4, 10)
tr2 = DATA[S2]["train"].sample(min(5000, len(DATA[S2]["train"])), random_state=0)
ax.scatter(tr2["set1"], tr2["set2"], c=tr2["cond"], s=4, cmap="tab10")
ax.set_xlabel("setting 1 (altitude)"); ax.set_ylabel("setting 2 (Mach)"); ax.set_title(f"{S2} operating conditions (KMeans=6)")
# (d) FD002 s2：原始 vs 工况归一化后
u2 = DATA[S2]["train"][DATA[S2]["train"]["unit"] == 1]
ax = fig.add_subplot(3, 4, 11)
ax.plot(u2["cycle"], u2["s2"], ".", ms=3); ax.set_title(f"{S2} unit1 s2 raw"); ax.set_xlabel("cycle")
ax = fig.add_subplot(3, 4, 12)
g = DATA[S2]["train"].groupby("cond")["s2"]
z = (DATA[S2]["train"]["s2"] - g.transform("mean")) / g.transform("std")
ax.plot(u2["cycle"], z[u2.index], ".", ms=3, color="tab:green"); ax.set_title(f"{S2} unit1 s2 condition-normalized"); ax.set_xlabel("cycle")
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_eda.png", dpi=120); plt.show()

# %% [markdown]
# ## 4. 预处理：按发动机划分、工况归一化、滑动窗口
#
# - 归一化参数（每个工况的均值/标准差）**只用训练部分的发动机**拟合，再用到验证和测试上。
# - 训练窗口：每个窗口的标签是窗口最后一个循环的 RUL（截断到 125）。
# - 测试：每台发动机只取最后 30 个循环（不足则在前面用第一行补齐），与 RUL_FD00x.txt 对比。

# %%
def split_units(s, seed=0):
    units = np.array(sorted(DATA[s]["train"]["unit"].unique()))
    rng = np.random.RandomState(seed)
    rng.shuffle(units)
    n_val = max(1, int(round(len(units) * VAL_FRAC)))
    return set(units[n_val:]), set(units[:n_val])

def fit_norm(df):
    stats = {}
    for c, g in df.groupby("cond"):
        stats[c] = (g[FEATS].mean().values, g[FEATS].std().values + 1e-8)
    return stats

def apply_norm(df, stats):
    X = df[FEATS].values.astype(np.float32).copy()
    for c, (m, sd) in stats.items():
        idx = (df["cond"].values == c)
        X[idx] = (X[idx] - m) / sd
    return X

def make_windows(df, X, label=True):
    """所有完整窗口（训练/验证）。返回 (N, WIN, F)、y、unit、cycle。"""
    xs, ys, us, cs = [], [], [], []
    for u, idx in df.groupby("unit").indices.items():
        xu = X[idx]
        if len(xu) < WIN:
            xu = np.vstack([np.repeat(xu[:1], WIN - len(xu), 0), xu])
            idx = np.concatenate([np.repeat(idx[:1], WIN - len(idx)), idx])
        n = len(xu) - WIN + 1
        sw = np.lib.stride_tricks.sliding_window_view(xu, (WIN, xu.shape[1]))[:, 0]
        xs.append(sw)
        last = idx[WIN - 1:]
        if label:
            ys.append(df["RUL"].values[last])
        us.append(np.full(n, u)); cs.append(df["cycle"].values[last])
    X3 = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.float32) if label else None
    return X3, y, np.concatenate(us), np.concatenate(cs)

def last_windows(df, X):
    xs, us = [], []
    for u, idx in df.groupby("unit").indices.items():
        xu = X[idx]
        if len(xu) < WIN:
            xu = np.vstack([np.repeat(xu[:1], WIN - len(xu), 0), xu])
        xs.append(xu[-WIN:]); us.append(u)
    return np.stack(xs).astype(np.float32), np.array(us)

PREP = {}
for s in SUBSETS:
    tr, te = DATA[s]["train"], DATA[s]["test"]
    tr_units, va_units = split_units(s)
    dtr = tr[tr["unit"].isin(tr_units)].reset_index(drop=True)
    dva = tr[tr["unit"].isin(va_units)].reset_index(drop=True)
    stats = fit_norm(dtr)
    Xtr, ytr, _, _ = make_windows(dtr, apply_norm(dtr, stats))
    Xva, yva, _, _ = make_windows(dva, apply_norm(dva, stats))
    Xte_all = apply_norm(te, stats)
    Xte, te_units = last_windows(te, Xte_all)
    Xtraj, _, traj_u, traj_c = make_windows(te, Xte_all, label=False)   # 用于画测试发动机的 RUL 轨迹
    PREP[s] = dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, te_units=te_units, yte=DATA[s]["rul"],
                   Xtraj=Xtraj, traj_u=traj_u, traj_c=traj_c,
                   te_last=te.groupby("unit")["cycle"].max().values)
    print(f"{s}: train windows {Xtr.shape}  val windows {Xva.shape}  test {Xte.shape}  ({len(tr_units)}/{len(va_units)} 台)")

# %% [markdown]
# ## 5. 指标

# %%
def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))

def phm08_score(y, p):
    """PHM08 评分：d = 预测 − 真实；d<0（早预测）exp(-d/13)-1，d>0（晚预测）exp(d/10)-1，求和。越小越好。"""
    d = np.asarray(p) - np.asarray(y)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))

# %% [markdown]
# ## 6. 基线：窗口统计特征 + Ridge / LightGBM
# 每个传感器在窗口内取 6 个统计量：最后值、均值、标准差、最小、最大、线性斜率 → 14×6 = 84 个特征。

# %%
_t = np.arange(WIN, dtype=np.float32); _t = (_t - _t.mean()) / ((_t - _t.mean()) ** 2).sum()
def window_stats(X3):
    return np.concatenate([X3[:, -1], X3.mean(1), X3.std(1), X3.min(1), X3.max(1),
                           np.einsum("nwf,w->nf", X3, _t)], axis=1)

RESULTS = {s: {} for s in SUBSETS}     # RESULTS[s][model] = dict(rmse, score, ...)
PREDS = {s: {} for s in SUBSETS}       # 测试集最后窗口预测
TRAJ = {s: {} for s in SUBSETS}        # 测试发动机全轨迹预测
CURVES = {s: {} for s in SUBSETS}      # 训练曲线
FIT_TIME = {s: {} for s in SUBSETS}

for s in SUBSETS:
    P = PREP[s]
    Ftr, Fva, Fte, Ftj = map(window_stats, [P["Xtr"], P["Xva"], P["Xte"], P["Xtraj"]])
    t0 = time.time()
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Ftr, P["ytr"])
    PREDS[s]["ridge"] = np.clip(ridge.predict(Fte), 0, None)
    TRAJ[s]["ridge"] = np.clip(ridge.predict(Ftj), 0, None)
    FIT_TIME[s]["ridge"] = time.time() - t0
    if HAS_LGB:
        t0 = time.time()
        m = lgb.LGBMRegressor(n_estimators=150 if QUICK else 2000, learning_rate=0.03, num_leaves=31,
                              min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              reg_lambda=1.0, random_state=0, verbose=-1)
        m.fit(Ftr, P["ytr"], eval_set=[(Fva, P["yva"])], eval_metric="rmse",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        PREDS[s]["lgbm"] = np.clip(m.predict(Fte), 0, None)
        TRAJ[s]["lgbm"] = np.clip(m.predict(Ftj), 0, None)
        FIT_TIME[s]["lgbm"] = time.time() - t0
        print(f"{s}: LightGBM best_iter={m.best_iteration_}  val RMSE={rmse(P['yva'], m.predict(Fva)):.2f}")
    for k in PREDS[s]:
        print(f"  {s} {k:6s} test RMSE={rmse(P['yte'], PREDS[s][k]):.2f}  score={phm08_score(P['yte'], PREDS[s][k]):.0f}")

# %% [markdown]
# ## 7. 深度模型（GPU）：1D-CNN、LSTM、Transformer
# - 输入：(批, 30, 14)。损失 MSE，Adam，ReduceLROnPlateau，按验证 RMSE 早停并恢复最佳权重。
# - 目标缩放到 RUL/125 再训练。每个模型用 3 个随机种子训练，测试预测取平均（降低随机性）。
# - 数据整体放在 GPU 上手动分批，避免 DataLoader 开销。

# %%
class CNN1D(nn.Module):
    def __init__(self, f, h=64, drop=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(f, h, 5, padding=2), nn.BatchNorm1d(h), nn.ReLU(),
            nn.Conv1d(h, h, 5, padding=2), nn.BatchNorm1d(h), nn.ReLU(),
            nn.Conv1d(h, h, 3, padding=1), nn.BatchNorm1d(h), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(h * WIN, 100), nn.ReLU(), nn.Linear(100, 1))
    def forward(self, x):                      # x: (B, T, F)
        return self.head(self.net(x.transpose(1, 2))).squeeze(-1)

class LSTMNet(nn.Module):
    def __init__(self, f, h=64, drop=0.2):
        super().__init__()
        self.lstm = nn.LSTM(f, h, num_layers=2, batch_first=True, dropout=drop)
        self.head = nn.Sequential(nn.Linear(h, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 1))
    def forward(self, x):
        o, _ = self.lstm(x)
        return self.head(o[:, -1]).squeeze(-1)

class TransformerNet(nn.Module):
    def __init__(self, f, d=64, heads=4, layers=2, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(f, d)
        self.pos = nn.Parameter(torch.randn(1, WIN, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=128, dropout=drop, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x):
        z = self.enc(self.inp(x) + self.pos)
        return self.head(torch.cat([z[:, -1], z.mean(1)], -1)).squeeze(-1)

MODEL_FN = {"cnn": CNN1D, "lstm": LSTMNet, "transformer": TransformerNet}

@torch.no_grad()
def predict(model, X, bs=4096):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model(X[i:i + bs]).float().cpu().numpy() * RUL_CAP)   # 网络输出的是 RUL/125
    return np.concatenate(out) if out else np.zeros(0)

def train_one(name, P, seed):
    set_seed(seed)
    Xtr = torch.tensor(P["Xtr"], device=DEVICE); ytr = torch.tensor(P["ytr"] / RUL_CAP, device=DEVICE)   # 目标缩放到 0–1，收敛更快
    Xva = torch.tensor(P["Xva"], device=DEVICE); yva = P["yva"]
    model = MODEL_FN[name](Xtr.shape[2]).to(DEVICE)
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
            loss = lossf(model(Xtr[b]), ytr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b); n += len(b)
        v = rmse(yva, predict(model, Xva))
        hist["train"].append(float(np.sqrt(tot / n)) * RUL_CAP); hist["val"].append(v)
        sched.step(v)
        if v < best - 1e-3:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, hist, best

for s in SUBSETS:
    P = PREP[s]
    Xte_t = torch.tensor(P["Xte"], device=DEVICE); Xtj_t = torch.tensor(P["Xtraj"], device=DEVICE)
    for name in DEEP_MODELS:
        t0 = time.time()
        pt, pj, vals = [], [], []
        for seed in SEEDS:
            model, hist, bv = train_one(name, P, seed)
            pt.append(predict(model, Xte_t)); pj.append(predict(model, Xtj_t)); vals.append(bv)
            if seed == SEEDS[0]:
                CURVES[s][name] = hist
            del model
        PREDS[s][name] = np.clip(np.mean(pt, 0), 0, None)
        TRAJ[s][name] = np.clip(np.mean(pj, 0), 0, None)
        FIT_TIME[s][name] = time.time() - t0
        seed_rmse = [rmse(P["yte"], np.clip(p, 0, None)) for p in pt]
        RESULTS[s].setdefault("_seed_rmse", {})[name] = seed_rmse
        print(f"{s} {name:11s} val RMSE(各种子)={np.round(vals, 2).tolist()}  "
              f"test RMSE 平均预测={rmse(P['yte'], PREDS[s][name]):.2f}  单种子={np.round(seed_rmse, 2).tolist()}  "
              f"{time.time() - t0:.0f}s  (累计 {(time.time() - T_START) / 60:.1f} min)")
    # 深度模型平均集成
    PREDS[s]["ensemble"] = np.mean([PREDS[s][k] for k in DEEP_MODELS], 0)
    TRAJ[s]["ensemble"] = np.mean([TRAJ[s][k] for k in DEEP_MODELS], 0)

# %% [markdown]
# ## 8. 测试集结果（官方 test + RUL 文件，每台发动机最后一个窗口）
# - **主指标**：RMSE 与 PHM08 Score，真实 RUL 直接用 RUL_FD00x.txt（不截断）。
# - 另外给出 `RMSE_capped`：把真实 RUL 也截断到 125 后的 RMSE（部分论文这样报告，便于对照）。

# %%
MODELS = list(PREDS[SUBSETS[0]].keys())
rows = []
for s in SUBSETS:
    y = PREP[s]["yte"]
    for k in MODELS:
        p = PREDS[s][k]
        r = dict(subset=s, model=k, rmse=rmse(y, p), rmse_capped=rmse(np.minimum(y, RUL_CAP), p),
                 score=phm08_score(y, p), mae=float(np.mean(np.abs(y - p))), fit_time_s=FIT_TIME[s].get(k, 0.0))
        RESULTS[s][k] = r; rows.append(r)
res_df = pd.DataFrame(rows)
tbl = res_df.pivot(index="model", columns="subset", values="rmse").loc[MODELS]
tbl["mean"] = tbl.mean(1)
tbl_s = res_df.pivot(index="model", columns="subset", values="score").loc[MODELS]
print("测试 RMSE（越小越好）：\n", tbl.round(2).to_string())
print("\nPHM08 Score（越小越好）：\n", tbl_s.round(0).to_string())
CAP_FLOOR = {s: rmse(PREP[s]["yte"], np.minimum(PREP[s]["yte"], RUL_CAP)) for s in SUBSETS}
print("\n注意：模型输出最大约 125，真实 RUL > 125 的测试发动机一定有误差。"
      "即使预测完全等于 min(真实RUL,125)，不截断 RMSE 也有下限：", {k: round(v, 2) for k, v in CAP_FLOOR.items()})
print("\nRMSE_capped：\n", res_df.pivot(index="model", columns="subset", values="rmse_capped").loc[MODELS].round(2).to_string())

# %% [markdown]
# ### 与文献参考值对比
# 下面是文献中常被引用的 RMSE（**仅作参考**，不同论文的验证方式、标签截断、窗口长度不完全一致，不能严格横比）：
# - CNN：Babu et al., 2016；LSTM：Zheng et al., 2017；DCNN：Li, Ding & Sun, *Reliability Engineering & System Safety* 172 (2018) 1–11。
# - 数值转引自 PMC7764061（双通道 CNN-BiLSTM 论文，*Sensors* 2020）表 2。

# %%
LIT = pd.DataFrame({
    "FD001": [18.45, 16.14, 12.61], "FD002": [30.29, 24.49, 22.36],
    "FD003": [19.82, 16.18, 12.64], "FD004": [29.16, 28.17, 23.31]},
    index=["[lit] CNN (Babu 2016)", "[lit] LSTM (Zheng 2017)", "[lit] DCNN (Li 2018)"])[SUBSETS]
LIT["mean"] = LIT.mean(1)
cmp_tbl = pd.concat([tbl.round(2), LIT])
print(cmp_tbl.to_string())

# %% [markdown]
# ## 9. 图

# %%
# 9.1 各模型各子集 RMSE
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
x = np.arange(len(SUBSETS)); w = 0.8 / len(MODELS)
for i, k in enumerate(MODELS):
    axes[0].bar(x + i * w, [RESULTS[s][k]["rmse"] for s in SUBSETS], w, label=k)
for j, (name, vals) in enumerate(LIT.drop(columns="mean").iterrows()):
    axes[0].scatter(x + 0.4 - w / 2, vals.values, marker=["x", "+", "*"][j], s=80, color="k", zorder=5, label=name)
axes[0].set_xticks(x + 0.4 - w / 2); axes[0].set_xticklabels(SUBSETS); axes[0].set_ylabel("test RMSE (cycles)")
axes[0].set_title("Test RMSE per model per subset (markers = literature reference)"); axes[0].legend(fontsize=7, ncol=2)
for i, k in enumerate(MODELS):
    axes[1].bar(x + i * w, [RESULTS[s][k]["score"] for s in SUBSETS], w, label=k)
axes[1].set_yscale("log"); axes[1].set_xticks(x + 0.4 - w / 2); axes[1].set_xticklabels(SUBSETS)
axes[1].set_title("PHM08 score (log, lower is better)"); axes[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_rmse_score.png", dpi=130); plt.show()

# %%
# 9.2 测试集：预测 vs 真实 RUL（最好的模型 = 4 个子集平均 RMSE 最低）
BEST = tbl["mean"].idxmin()
print("平均 RMSE 最好的模型:", BEST)
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for j, s in enumerate(SUBSETS):
    y, p = PREP[s]["yte"], PREDS[s][BEST]
    ax = axes[0, j]
    ax.scatter(y, p, s=10, alpha=0.7); m = max(y.max(), p.max()) + 5
    ax.plot([0, m], [0, m], "k--", lw=1); ax.axhline(RUL_CAP, color="gray", lw=0.6, ls=":")
    ax.set_title(f"{s} {BEST}: RMSE {rmse(y, p):.2f}"); ax.set_xlabel("true RUL"); ax.set_ylabel("predicted RUL")
    ax = axes[1, j]
    o = np.argsort(y)
    ax.plot(y[o], "k-", lw=1.5, label="true"); ax.plot(p[o], ".", ms=4, label=BEST)
    ax.set_title(f"{s}: test units sorted by true RUL"); ax.set_xlabel("unit (sorted)"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_pred_vs_true.png", dpi=130); plt.show()

# %%
# 9.3 几台测试发动机的 RUL 轨迹（每个循环都预测一次；真实 RUL = 最终 RUL + 剩余循环数）
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for j, s in enumerate(SUBSETS):
    P = PREP[s]
    lengths = dict(zip(P["te_units"], P["te_last"]))
    long_units = sorted(lengths, key=lambda u: -lengths[u])[:2]   # 选两台最长的
    for i, u in enumerate(long_units):
        ax = axes[i, j]
        mask = P["traj_u"] == u
        cyc = P["traj_c"][mask]
        rul_end = P["yte"][list(P["te_units"]).index(u)]
        true_traj = rul_end + (lengths[u] - cyc)
        ax.plot(cyc, true_traj, "k-", lw=1.5, label="true RUL")
        ax.plot(cyc, np.minimum(true_traj, RUL_CAP), "k:", lw=1, label=f"capped {RUL_CAP}")
        for k in ["lgbm", BEST] if "lgbm" in MODELS and BEST != "lgbm" else [BEST]:
            ax.plot(cyc, TRAJ[s][k][mask], lw=1, label=k)
        ax.set_title(f"{s} test unit {u}"); ax.set_xlabel("cycle"); ax.set_ylabel("RUL"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_rul_trajectories.png", dpi=130); plt.show()

# %%
# 9.4 训练曲线（种子 0）
fig, axes = plt.subplots(len(DEEP_MODELS), 4, figsize=(18, 3.2 * len(DEEP_MODELS)), squeeze=False)
for i, k in enumerate(DEEP_MODELS):
    for j, s in enumerate(SUBSETS):
        h = CURVES[s][k]; ax = axes[i, j]
        ax.plot(h["train"], label="train RMSE"); ax.plot(h["val"], label="val RMSE (unit split)")
        ax.set_title(f"{s} {k}"); ax.set_xlabel("epoch"); ax.set_ylim(0, max(60, min(h['val'][0], 120))); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "fig_training_curves.png", dpi=120); plt.show()

# %% [markdown]
# ## 10. 保存结果

# %%
pred_rows = []
for s in SUBSETS:
    for i, u in enumerate(PREP[s]["te_units"]):
        r = dict(subset=s, unit=int(u), last_cycle=int(PREP[s]["te_last"][i]), true_rul=float(PREP[s]["yte"][i]))
        for k in MODELS:
            r[f"pred_{k}"] = round(float(PREDS[s][k][i]), 2)
        pred_rows.append(r)
pd.DataFrame(pred_rows).to_csv(OUT_DIR / "predictions.csv", index=False)

out = dict(
    quick_mode=QUICK, window=WIN, rul_cap=RUL_CAP, val_frac=VAL_FRAC, seeds=SEEDS, max_epochs=MAX_EPOCHS,
    patience=PATIENCE, dropped_sensors=DROP, features=FEATS, device=str(DEVICE),
    data_dir=str(DATA_DIR), best_model_by_mean_rmse=BEST,
    test_rmse=tbl.round(3).to_dict(), test_score=tbl_s.round(1).to_dict(),
    per_subset={s: {k: v for k, v in RESULTS[s].items()} for s in SUBSETS},
    test_rmse_capped=res_df.pivot(index="model", columns="subset", values="rmse_capped").loc[MODELS].round(3).to_dict(),
    cap_floor_rmse=CAP_FLOOR,
    literature_reference_rmse=LIT.to_dict(),
    literature_note="Reference values only; quoted from PMC7764061 Table 2 (Babu 2016 CNN, Zheng 2017 LSTM, Li 2018 DCNN). Protocols differ.",
    runtime_min=round((time.time() - T_START) / 60, 2),
)
with open(OUT_DIR / "results.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=float)

lines = [f"C-MAPSS RUL 预测结果 ({'QUICK 冒烟测试' if QUICK else '完整模式'})，设备 {DEVICE}，总耗时 {out['runtime_min']} 分钟", ""]
lines.append("测试 RMSE（真实 RUL 不截断；每台发动机最后一个窗口）：")
lines.append(tbl.round(2).to_string()); lines.append("")
lines.append("PHM08 Score："); lines.append(tbl_s.round(0).to_string()); lines.append("")
lines.append("文献参考值（仅供参考，评估设置不完全相同）："); lines.append(LIT.round(2).to_string()); lines.append("")
lines.append("测试 RMSE_capped（真实 RUL 也截断到 125，部分论文这样报告）：")
lines.append(res_df.pivot(index="model", columns="subset", values="rmse_capped").loc[MODELS].round(2).to_string()); lines.append("")
lines.append("截断带来的不截断 RMSE 下限（预测 = min(真实RUL,125) 时）：" + ", ".join(f"{k} {v:.2f}" for k, v in CAP_FLOOR.items()))
lines.append("→ FD002/FD004 测试集中有很多 RUL>125 的发动机，所以不截断 RMSE 偏高；与文献对比时要注意评估口径。"); lines.append("")
lines.append(f"平均 RMSE 最好的模型：{BEST}（平均 {tbl.loc[BEST, 'mean']:.2f}）")
lines.append("说明：")
lines.append("- 训练/验证按发动机划分（80/20），验证集只用于早停和 LightGBM 迭代数；测试标签不参与任何训练或选择。")
lines.append("- FD002/FD004 先按 KMeans(6) 工况分组再做 z-score，这是这两个子集能学好的关键。")
lines.append("- FD003/FD004 含两种故障模式，FD002/FD004 有 6 种工况，因此误差普遍高于 FD001。")
lines.append(f"- 深度模型为 {len(SEEDS)} 个种子平均；集成 = CNN/LSTM/Transformer 的等权平均。")
lines.append("- 'BEST' 是看完测试结果后选的，只用于画图，不应当作模型选择的依据（严格来说应以验证集选）。")
(OUT_DIR / "discussion.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print("\n输出文件:", sorted(p.name for p in OUT_DIR.iterdir()))
