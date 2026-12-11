"""第 2 讲补充图：梯度下降与条件数、小批量噪声、初始化与方差传播。全部为模拟数据。"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import sci_palette as sp
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

def plain_log(ax, axis='y'):
    fmt = FuncFormatter(lambda v, _: f'{v:g}' if v >= 1e-3 else f'1e{int(round(np.log10(v)))}')
    for a in ([ax.xaxis] if axis in ('x', 'both') else []) + ([ax.yaxis] if axis in ('y', 'both') else []):
        a.set_major_formatter(fmt); a.set_minor_formatter(NullFormatter())

sp.apply()
rng = np.random.default_rng(7)

# ---------- 公共：两个协变量的 logistic 回归 ----------
N = 400
age = rng.normal(60, 10, N)                 # 量纲大
marker = 3 + 0.6 * (age - 60) / 10 + rng.normal(0, 0.8, N)   # 与年龄相关、均值不为 0
eta = -0.5 + 0.06 * (age - 60) + 0.8 * (marker - 3)
t = rng.binomial(1, 1 / (1 + np.exp(-eta)))

def nll_grad_hess(beta, X, t):
    p = 1 / (1 + np.exp(-X @ beta))
    nll = -np.mean(t * np.log(p + 1e-12) + (1 - t) * np.log(1 - p + 1e-12))
    g = X.T @ (p - t) / len(t)
    H = (X * (p * (1 - p))[:, None]).T @ X / len(t)
    return nll, g, H

def run(X, method, steps, lr, mom=0.9, start=None):
    b = np.zeros(X.shape[1]) if start is None else start.copy()
    v = np.zeros_like(b); path = [b.copy()]
    for _ in range(steps):
        _, g, H = nll_grad_hess(b, X, t)
        if method == 'gd':
            b = b - lr * g
        elif method == 'mom':
            v = mom * v - lr * g; b = b + v
        elif method == 'newton':
            b = b - np.linalg.solve(H, g)
        path.append(b.copy())
    return np.array(path)

# 只画两个斜率：截距固定在 MLE，二维切片上比较三种算法
def mle(X):
    b = np.zeros(X.shape[1])
    for _ in range(50):
        f, g, H = nll_grad_hess(b, X, t)
        step = np.linalg.solve(H, g); a = 1.0
        while nll_grad_hess(b - a * step, X, t)[0] > f and a > 1e-4:
            a /= 2
        b = b - a * step
    return b

def panel(ax, X, title, lr_gd, lr_mom, half_width, steps=60):
    bhat = mle(X)
    c1, c2 = bhat[1], bhat[2]
    r1 = (c1 - half_width[0], c1 + half_width[0]); r2 = (c2 - half_width[1], c2 + half_width[1])
    B1, B2 = np.meshgrid(np.linspace(*r1, 160), np.linspace(*r2, 160))
    Z = np.array([[nll_grad_hess(np.array([bhat[0], B1[i, j], B2[i, j]]), X, t)[0]
                   for j in range(B1.shape[1])] for i in range(B1.shape[0])])
    ax.contour(B1, B2, Z, levels=np.quantile(Z, np.linspace(0.005, 0.6, 14)), colors=sp.LIGHT, linewidths=0.6)
    start = np.array([bhat[0], c1 - 0.8 * half_width[0], c2 + 0.8 * half_width[1]])
    for meth, lr, col, lab in [('gd', lr_gd, sp.CONTRAST, f'梯度下降（{steps} 步）'),
                               ('mom', lr_mom, sp.GREEN, f'带动量的梯度下降（{steps} 步）'),
                               ('newton', None, sp.FOCAL, 'Newton–Raphson / IRLS（4 步）')]:
        n = 4 if meth == 'newton' else steps
        b = start.copy(); v = np.zeros(3); path = [b[1:].copy()]
        for _ in range(n):
            f, g, H = nll_grad_hess(b, X, t)
            g[0] = 0
            if meth == 'gd':
                b = b - lr * g
            elif meth == 'mom':
                v = 0.9 * v - lr * g; b = b + v
            else:                                   # 带步长减半的 Newton（实际的 IRLS 实现也这样防止过冲）
                step = np.linalg.solve(H[1:, 1:], g[1:]); a = 1.0
                while a > 1e-4:
                    trial = b.copy(); trial[1:] = b[1:] - a * step
                    if nll_grad_hess(trial, X, t)[0] <= f: break
                    a /= 2
                b = trial
            path.append(b[1:].copy())
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], '-o', color=col, ms=1.8, lw=0.9, label=lab)
    ax.plot(c1, c2, '*', color=sp.INK, ms=7, zorder=5)
    ax.set_xlim(*r1); ax.set_ylim(*r2)
    ax.set_title(title)
    return bhat

X_raw = np.column_stack([np.ones(N), age / 10, marker])          # 年龄以 10 岁为单位但未中心化
X_std = np.column_stack([np.ones(N), (age - age.mean()) / age.std(), (marker - marker.mean()) / marker.std()])
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
panel(axes[0], X_raw, '(a) 协变量未标准化：等高线又扁又斜', 0.19, 0.01, (0.9, 0.9))
axes[0].set_xlabel('年龄（每 10 岁）的系数'); axes[0].set_ylabel('标志物的系数')
panel(axes[1], X_std, '(b) 标准化之后：等高线接近圆', 1.0, 0.3, (0.9, 0.9))
axes[1].set_xlabel('年龄（标准化）的系数'); axes[1].set_ylabel('标志物（标准化）的系数')
axes[1].legend(loc='upper left', fontsize=6)
for ax in axes: ax.grid(False)
sp.save(fig, ROOT / 'figures' / 'L02-conditioning')

# ---------- 图 2：小批量梯度的噪声 ----------
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))
bhat = mle(X_std)
per_obs = lambda b: X_std * ((1 / (1 + np.exp(-X_std @ b))) - t)[:, None]   # 每个观测的梯度贡献
ax = axes[0]
for B, col in [(1, sp.ORANGE), (16, sp.GREEN), (N, sp.FOCAL)]:
    b = np.array([bhat[0], bhat[1] - 0.7, bhat[2] + 0.7]); path = [b[1:].copy()]
    for k in range(150):
        idx = rng.choice(N, B, replace=False)
        g = per_obs(b)[idx].mean(0); g[0] = 0
        b = b - 0.6 * g
        path.append(b[1:].copy())
    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], '-', color=col, lw=0.8, label=f'批量 $B={B}$' + ('（全部数据）' if B == N else ''))
ax.plot(bhat[1], bhat[2], '*', color=sp.INK, ms=7, zorder=5)
ax.set_xlabel('年龄（标准化）的系数'); ax.set_ylabel('标志物（标准化）的系数')
ax.set_title('(a) 同样 150 步、学习率 0.6')
ax.legend(fontsize=6, loc='upper right'); ax.grid(False)

ax = axes[1]
G = per_obs(np.array([bhat[0], 0.0, 0.0]))[:, 1]          # 在某个非最优点上，一个斜率方向的梯度
full = G.mean()
Bs = np.array([1, 2, 4, 8, 16, 32, 64, 128])
sds = [np.std([G[rng.choice(N, B, replace=False)].mean() for _ in range(3000)]) for B in Bs]
ax.loglog(Bs, sds, 'o-', color=sp.FOCAL, ms=3, label='模拟的标准差')
ax.loglog(Bs, G.std() / np.sqrt(Bs), '--', color=sp.INK2, lw=0.9, label=r'$\sigma_g/\sqrt{B}$')
ax.set_xlabel('批量大小 $B$'); ax.set_ylabel('小批量梯度的标准差')
ax.set_title('(b) 小批量梯度是样本均值')
plain_log(ax, 'both'); ax.set_yticks([0.03, 0.1, 0.3]); ax.set_xticks([1, 4, 16, 64])
ax.legend(fontsize=6.5)
sp.save(fig, ROOT / 'figures' / 'L02-sgd-noise')

# ---------- 图 3：初始化的方差与激活值传播 ----------
D, L = 256, 40
x0 = rng.normal(0, 1, (500, D))
fig, ax = plt.subplots(figsize=(3.6, 2.6))
for c, col, lab in [(1.0, sp.CONTRAST, r'$\sigma_w^2=1/D$'), (2.0, sp.FOCAL, r'$\sigma_w^2=2/D$（He 初始化）'),
                    (3.0, sp.ORANGE, r'$\sigma_w^2=3/D$')]:
    z = x0.copy(); sds = []
    for l in range(L):
        W = rng.normal(0, np.sqrt(c / D), (D, D))
        z = np.maximum(z @ W, 0)
        sds.append(np.sqrt(np.mean(z ** 2)))
    ax.semilogy(range(1, L + 1), sds, color=col, label=lab)
ax.set_xlabel('层数'); ax.set_ylabel('激活值的均方根（对数轴）')
ax.set_title('ReLU 网络逐层的激活值大小')
plain_log(ax, 'y')
ax.legend(fontsize=6.5)
sp.save(fig, ROOT / 'figures' / 'L02-init')
