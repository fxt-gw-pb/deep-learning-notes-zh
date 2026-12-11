"""第 3 讲补充图：早停与岭回归、线性回归里的双下降、过拟合与校准。全部为模拟数据。"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply()
rng = np.random.default_rng(3)

# ---------- 图 1：早停路径 vs 岭回归路径 ----------
N, P = 80, 6
C = 0.6 ** np.abs(np.subtract.outer(np.arange(P), np.arange(P)))   # AR(1) 相关的协变量
X = rng.multivariate_normal(np.zeros(P), C, N)
X = (X - X.mean(0)) / X.std(0)
beta_true = np.array([1.2, 0.0, -0.8, 0.5, 0.0, 0.3])
y = X @ beta_true + rng.normal(0, 1.2, N); y = y - y.mean()
U, d, Vt = np.linalg.svd(X, full_matrices=False)
lams = np.logspace(-2, 4, 200)
ridge = np.array([Vt.T @ (d / (d ** 2 + l) * (U.T @ y)) for l in lams])
df_ridge = np.array([np.sum(d ** 2 / (d ** 2 + l)) for l in lams])
eta = 0.02 / d.max() ** 2
steps = np.unique(np.logspace(0, 5.3, 300).astype(int))
b = np.zeros(P); gd = []; k = 0
for s in range(1, steps.max() + 1):
    b = b + eta * X.T @ (y - X @ b)
    if s in steps: gd.append(b.copy())
gd = np.array(gd)
df_gd = np.array([np.sum(1 - (1 - eta * d ** 2) ** s) for s in steps])   # GD 的“有效自由度”
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
for j in range(P):
    axes[0].plot(df_ridge, ridge[:, j], color=sp.CATEGORICAL[j % 6], lw=1.1)
    axes[1].plot(df_gd, gd[:, j], color=sp.CATEGORICAL[j % 6], lw=1.1, label=f'$\\beta_{j+1}$')
axes[0].set_title('(a) 岭回归：$\\lambda$ 从大到小'); axes[0].set_xlabel('有效自由度 $\\mathrm{df}(\\lambda)$')
axes[1].set_title('(b) 梯度下降：从 0 出发，步数从少到多'); axes[1].set_xlabel('有效自由度 $\\sum_j[1-(1-\\eta d_j^2)^\\tau]$')
axes[0].set_ylabel('系数')
axes[1].legend(fontsize=6, ncol=2, loc='lower left')
sp.save(fig, ROOT / 'figures' / 'L03-earlystop-ridge')

# ---------- 图 2：随机 ReLU 特征回归（只拟合最后一层的两层网络）里的双下降 ----------
N, d_in, sigma = 100, 5, 0.3
def ftrue(X):
    return np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] ** 2 - 0.5 * X[:, 2] * X[:, 3] + 0.3 * X[:, 4]
Pmax = 3000
ps = np.unique(np.concatenate([np.arange(5, 80, 5), np.arange(80, 121, 2), np.arange(125, 400, 15), np.arange(400, 3001, 150)]))
reps = 40
mse_mn = np.zeros(len(ps)); mse_rid = np.zeros(len(ps)); norm_mn = np.zeros(len(ps))
lam_grid = np.logspace(-4, 2, 25)
Xte = rng.normal(0, 1, (3000, d_in)); fte = ftrue(Xte)
for r in range(reps):
    W = rng.normal(0, 1, (d_in, Pmax)) / np.sqrt(d_in); bvec = rng.uniform(-1, 1, Pmax)   # 每次重复都重新抽第一层
    feat = lambda X, p: np.maximum(X @ W[:, :p] + bvec[:p], 0)
    Fte_all = feat(Xte, Pmax)
    Xtr = rng.normal(0, 1, (N, d_in)); ytr = ftrue(Xtr) + rng.normal(0, sigma, N)
    Ftr_all = feat(Xtr, Pmax)
    for i, p in enumerate(ps):
        A = Ftr_all[:, :p]
        Ua, da, Vta = np.linalg.svd(A, full_matrices=False)
        keep = da > 1e-10 * da.max()
        coef = Ua[:, keep].T @ ytr
        bmn = Vta[keep].T @ (coef / da[keep])            # 最小范数最小二乘（p>N 时是插值）
        Fte = Fte_all[:, :p]
        mse_mn[i] += np.mean((Fte @ bmn - fte) ** 2) / reps
        norm_mn[i] += np.linalg.norm(bmn) / reps
        best = np.inf
        for l in lam_grid * da.max() ** 2:               # 理想化：取测试误差最小的 λ
            br = Vta[keep].T @ (da[keep] / (da[keep] ** 2 + l) * coef)
            best = min(best, np.mean((Fte @ br - fte) ** 2))
        mse_rid[i] += best / reps
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
ax = axes[0]
ax.plot(ps / N, mse_mn, color=sp.CONTRAST, lw=1.3, label='最小范数最小二乘（不加惩罚）')
ax.plot(ps / N, mse_rid, color=sp.FOCAL, lw=1.3, label='岭回归（取最优 $\\lambda$）')
ax.axvline(1, color=sp.CONTEXT, lw=0.8, ls='--')
ax.set_yscale('log'); ax.set_xscale('log'); ax.set_ylim(0.2, 60)
from matplotlib.ticker import FuncFormatter, NullFormatter
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.yaxis.set_minor_formatter(NullFormatter())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xticks([0.1, 0.3, 1, 3, 10, 30])
ax.set_xlabel('隐藏单元数 / 样本量  $p/N$（对数轴）'); ax.set_ylabel('测试均方误差（对数轴）')
ax.set_title('(a) 测试误差：在 $p=N$ 处出现尖峰')
ax.text(1.1, 25, '插值阈值\n$p=N$', fontsize=6.5, color=sp.INK2)
ax.legend(fontsize=6, loc='lower left')
ax = axes[1]
ax.plot(ps / N, norm_mn, color=sp.CONTRAST, lw=1.3)
ax.axvline(1, color=sp.CONTEXT, lw=0.8, ls='--')
ax.set_yscale('log'); ax.set_xscale('log')
for a_ in (ax.xaxis, ax.yaxis):
    a_.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); a_.set_minor_formatter(NullFormatter())
ax.set_xticks([0.1, 0.3, 1, 3, 10, 30])
ax.set_xlabel('隐藏单元数 / 样本量  $p/N$（对数轴）'); ax.set_ylabel('$\\|\\hat\\beta\\|_2$（对数轴）')
ax.set_title('(b) 估计值的范数也在 $p=N$ 处最大')
sp.save(fig, ROOT / 'figures' / 'L03-double-descent')

# ---------- 图 3：过拟合的 logistic 回归 → 预测过于极端；岭回归与温度缩放 ----------
from scipy.optimize import minimize
def fit_logit(X, t, lam=0.0):
    f = lambda b: (np.sum(np.logaddexp(0, X @ b) - t * (X @ b)) + 0.5 * lam * np.sum(b[1:] ** 2))
    g = lambda b: X.T @ (1 / (1 + np.exp(-X @ b)) - t) + lam * np.r_[0, b[1:]]
    return minimize(f, np.zeros(X.shape[1]), jac=g, method='L-BFGS-B').x
P, Ntr, Nva, Nte = 40, 200, 400, 20000
beta = np.zeros(P); beta[:5] = [0.9, -0.7, 0.6, 0.5, -0.4]
def gen(n):
    X = rng.normal(0, 1, (n, P)); t = rng.binomial(1, 1 / (1 + np.exp(-(-0.3 + X @ beta))))
    return np.column_stack([np.ones(n), X]), t
Xtr, ttr = gen(Ntr); Xva, tva = gen(Nva); Xte, tte = gen(Nte)
b_mle = fit_logit(Xtr, ttr)
lam_best, best = None, np.inf
for lam in np.logspace(-1, 3, 25):                     # 在验证集上选 λ
    bb = fit_logit(Xtr, ttr, lam); pv = 1 / (1 + np.exp(-Xva @ bb))
    ll = -np.mean(tva * np.log(pv) + (1 - tva) * np.log(1 - pv))
    if ll < best: best, lam_best, b_r = ll, lam, bb
# 温度缩放：在验证集上只估计一个斜率（截距固定为 0）
z_va = Xva @ b_mle
res = minimize(lambda a: np.sum(np.logaddexp(0, a[0] * z_va) - tva * a[0] * z_va), [1.0])
slope_T = res.x[0]
def calib_slope(z, t):
    Z = np.column_stack([np.ones_like(z), z]); return fit_logit(Z, t)[1]
curves = [('最大似然（40 个协变量，$N=200$）', Xte @ b_mle, sp.CONTRAST),
          ('岭回归（验证集选 $\\lambda$）', Xte @ b_r, sp.FOCAL),
          (f'最大似然 + 温度缩放（$1/T={slope_T:.2f}$）', slope_T * (Xte @ b_mle), sp.GREEN)]
fig, ax = plt.subplots(figsize=(3.6, 3.0))
ax.plot([0, 1], [0, 1], color=sp.CONTEXT, lw=0.8, ls='--')
bins = np.linspace(0, 1, 11)
for lab, z, col in curves:
    p = 1 / (1 + np.exp(-z)); idx = np.digitize(p, bins) - 1
    mp = [p[idx == k].mean() for k in range(10) if np.sum(idx == k) > 30]
    mo = [tte[idx == k].mean() for k in range(10) if np.sum(idx == k) > 30]
    ax.plot(mp, mo, 'o-', color=col, ms=2.5, lw=1.1, label=f'{lab}\n  校准斜率 {calib_slope(z, tte):.2f}')
ax.set_xlabel('预测概率（分 10 组的组内均值）'); ax.set_ylabel('实际发生率')
ax.set_title('测试集上的校准图')
ax.legend(fontsize=5.8, loc='upper left')
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
sp.save(fig, ROOT / 'figures' / 'L03-calibration')
print('温度缩放斜率', slope_T, 'lambda', lam_best)
