"""第 7 讲补充图：三种 Transformer 的注意力掩码；温度采样；归纳偏置与样本量（学习曲线交叉）。全部为模拟数据。"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import sci_palette as sp
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

sp.apply()
rng = np.random.default_rng(7)

# ---------- 图 1：注意力掩码 ----------
src = ['我', '爱', '统', '计', '学']
tgt = ['I', 'love', 'stats', 'EOS']
cmap = ListedColormap(['white', sp.FOCAL])
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5), gridspec_kw={'width_ratios': [5, 4, 5]})
panels = [(np.ones((5, 5)), src, src, '(a) 编码器：双向，全部可见'),
          (np.tril(np.ones((4, 4))), tgt, tgt, '(b) 解码器：因果掩码'),
          (np.ones((4, 5)), tgt, src, '(c) 交叉注意力')]
for ax, (M, rows, cols, title) in zip(axes, panels):
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=7)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=7)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True); ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which='minor', color=sp.CONTEXT, lw=0.5); ax.grid(which='major', visible=False)
    ax.tick_params(which='minor', length=0)
    ax.set_title(title, fontsize=8)
axes[0].set_ylabel('查询（谁在看）'); axes[0].set_xlabel('键（被看的）')
axes[1].set_xlabel('键（已生成的）'); axes[2].set_xlabel('键、值（来自编码器）')
sp.save(fig, ROOT / 'figures' / 'L07-masks')

# ---------- 图 3：温度对下一个 token 分布的影响 ----------
words = ['统计', '数据', '模型', '方法', '分析', '研究', '结果', '样本', '变量', '其他']
logits = np.array([3.0, 2.4, 2.1, 1.5, 1.2, 0.8, 0.5, 0.2, -0.3, -0.8])
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.2), sharey=True)
for ax, T in zip(axes, [0.5, 1.0, 2.0]):
    p = np.exp(logits / T); p /= p.sum()
    H = -(p * np.log(p)).sum()
    ax.bar(range(len(words)), p, color=sp.FOCAL if T == 1.0 else sp.CONTEXT, width=0.7)
    ax.set_xticks(range(len(words))); ax.set_xticklabels(words, fontsize=6, rotation=60)
    ax.set_title(f'$T={T}$：熵 {H:.2f} 奈特', fontsize=8)
    ax.grid(axis='x', visible=False)
axes[0].set_ylabel('下一个 token 的概率')
sp.save(fig, ROOT / 'figures' / 'L07-temperature')

if '--masks-only' in sys.argv:          # 只重画图 1（图 2 要算约 2 分钟）
    sys.exit()

# ---------- 图 2：强归纳偏置（可加模型）vs 弱归纳偏置（Gaussian 核岭回归）的学习曲线 ----------
from sklearn.preprocessing import SplineTransformer
P, sigma = 10, 0.8
def f(X):
    add = np.sin(1.5 * X[:, 0]) + np.sin(1.5 * X[:, 1]) + 0.5 * X[:, 2] - 0.4 * X[:, 3] ** 2 + 0.6 * np.tanh(2 * X[:, 4]) + 0.3 * X[:, 5]
    return add + 0.5 * X[:, 0] * X[:, 1]                    # 只有一个较弱的交互项
Xte = rng.normal(0, 1, (3000, P)); fte = f(Xte)
Ns = [50, 100, 200, 400, 800, 1600, 3200]
reps = 6
lams = np.logspace(-4, 3, 15)
res = {'add': np.zeros((len(Ns), reps)), 'krr': np.zeros((len(Ns), reps))}
def holdout_pick(fit_predict, X, y):
    n = len(y); idx = rng.permutation(n); va = idx[: n // 4]; tr = idx[n // 4:]
    errs = [np.mean((fit_predict(X[tr], y[tr], X[va], l) - y[va]) ** 2) for l in lams]
    return lams[int(np.argmin(errs))]
def additive(Xtr, ytr, Xnew, lam):
    st = SplineTransformer(n_knots=6, degree=3, extrapolation='linear').fit(Xtr)
    B = st.transform(Xtr); Bn = st.transform(Xnew); mu = B.mean(0)
    B = B - mu; Bn = Bn - mu
    beta = np.linalg.solve(B.T @ B + lam * len(ytr) * 1e-2 * np.eye(B.shape[1]), B.T @ (ytr - ytr.mean()))
    return ytr.mean() + Bn @ beta
def rbf(A, B, g):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-g * d)
def krr(Xtr, ytr, Xnew, lam, g=1 / (2 * P)):
    K = rbf(Xtr, Xtr, g); a = np.linalg.solve(K + lam * np.eye(len(ytr)), ytr - ytr.mean())
    return ytr.mean() + rbf(Xnew, Xtr, g) @ a
for i, N in enumerate(Ns):
    for r in range(reps):
        X = rng.normal(0, 1, (N, P)); y = f(X) + rng.normal(0, sigma, N)
        for name, fp in [('add', additive), ('krr', krr)]:
            lam = holdout_pick(fp, X, y)
            res[name][i, r] = np.mean((fp(X, y, Xte, lam) - fte) ** 2)
    print(N, res['add'][i].mean(), res['krr'][i].mean(), flush=True)
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for name, col, lab in [('add', sp.CONTRAST, '强先验：可加样条模型（不含交互）'), ('krr', sp.FOCAL, '弱先验：Gaussian 核岭回归（任意交互）')]:
    m = res[name].mean(1); se = res[name].std(1, ddof=1) / np.sqrt(reps)
    ax.plot(Ns, m, 'o-', color=col, ms=3, lw=1.3, label=lab)
    ax.fill_between(Ns, m - 2 * se, m + 2 * se, color=col, alpha=0.15, lw=0)
ax.axhline(0.25, color=sp.CONTEXT, lw=0.8, ls='--')
ax.text(Ns[0], 0.265, '可加模型的偏倚下限（交互项的方差 0.25）', fontsize=6.3, color=sp.INK2)
ax.set_xscale('log'); ax.set_yscale('log')
from matplotlib.ticker import FuncFormatter, NullFormatter
for a_ in (ax.xaxis, ax.yaxis):
    a_.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); a_.set_minor_formatter(NullFormatter())
ax.set_yticks([0.1, 0.2, 0.5, 1, 2]); ax.set_xticks(Ns)
ax.set_xlabel('训练样本量 $N$（对数轴）'); ax.set_ylabel('测试均方误差（对数轴）')
ax.set_title('样本少时强先验占优，样本多时灵活模型反超')
ax.legend(fontsize=6.3, loc='upper right')
sp.save(fig, ROOT / 'figures' / 'L07-inductive-bias')
