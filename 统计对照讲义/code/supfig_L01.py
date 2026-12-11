"""第 1 讲补充图：ReLU 隐藏单元 = 可学习节点的线性样条；网络参数不可识别。
数据全部为模拟数据。运行：python3 code/supfig_L01.py（在讲义根目录）"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply()
rng = np.random.default_rng(20261206)

# ---------- 图 1：单隐藏层 ReLU 网络 = 自由节点的线性样条 ----------
def target(x):
    return 0.4 * x + 1.2 * np.exp(-((x - 0.6) / 0.12) ** 2)   # 平缓趋势 + 局部尖峰

n = 160
x = np.sort(rng.uniform(-1, 1, n))
y = target(x) + rng.normal(0, 0.06, n)
K = 6
relu = lambda a: np.maximum(a, 0)

def net(theta, x):
    w, b, v, c = theta[:K], theta[K:2 * K], theta[2 * K:3 * K], theta[-1]
    return relu(np.outer(x, w) + b) @ v + c

best = None
for s in range(60):                       # 多个随机起点，取残差平方和最小者
    th0 = np.concatenate([rng.normal(0, 3, K), rng.normal(0, 1, K), rng.normal(0, 0.5, K), [0.0]])
    fit = least_squares(lambda th: net(th, x) - y, th0, method='lm', max_nfev=4000)
    if best is None or fit.cost < best.cost:
        best = fit
th = best.x
w, b, v, c = th[:K], th[K:2 * K], th[2 * K:3 * K], th[-1]
knots = -b / w
grid = np.linspace(-1, 1, 400)

# 固定等距节点的线性样条（同样 K 个节点），普通最小二乘
fixed_knots = np.linspace(-1, 1, K + 2)[1:-1]
def spline_design(x):
    return np.column_stack([np.ones_like(x), x] + [relu(x - k) for k in fixed_knots])
beta, *_ = np.linalg.lstsq(spline_design(x), y, rcond=None)

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
ax = axes[0]
ax.scatter(x, y, s=5, color=sp.LIGHT, zorder=1)
for j in range(K):
    ax.plot(grid, v[j] * relu(w[j] * grid + b[j]), lw=0.9, ls='--', color=sp.CATEGORICAL[j % 6])
ax.plot(grid, net(th, grid), color=sp.INK, lw=1.6, label='网络输出（各虚线之和 + 常数）')
ax.set_title('(a) 每个隐藏单元贡献一段“折线”')
ax.set_xlabel('$x$'); ax.set_ylabel('$y$')
ax.legend(loc='upper left', fontsize=6.5)
ax.set_ylim(-1.3, 1.9)

ax = axes[1]
ax.scatter(x, y, s=5, color=sp.LIGHT, zorder=1)
ax.plot(grid, spline_design(grid) @ beta, color=sp.CONTRAST, lw=1.4, label=f'固定等距 {K} 个节点的线性样条')
ax.plot(grid, net(th, grid), color=sp.FOCAL, lw=1.4, label=f'{K} 个 ReLU 隐藏单元的网络')
ax.plot(grid, target(grid), color=sp.INK2, lw=0.8, ls=':', label='真实函数')
inside = knots[(knots > -1) & (knots < 1)]
ax.plot(inside, np.full_like(inside, -1.2), '^', color=sp.FOCAL, ms=4, label='网络学到的节点 $-w^{(1)}_{j0}/w^{(1)}_j$')
ax.plot(fixed_knots, np.full_like(fixed_knots, -1.05), 'v', color=sp.CONTRAST, ms=4, label='固定节点')
ax.set_title('(b) 节点位置由数据决定')
ax.set_xlabel('$x$')
ax.legend(loc='upper left', fontsize=6)
sp.save(fig, ROOT / 'figures' / 'L01-relu-spline')
print('网络 RSS =', 2 * best.cost, ' 固定节点样条 RSS =', np.sum((spline_design(x) @ beta - y) ** 2))
print('学到的节点：', np.round(np.sort(inside), 3))

# ---------- 图 2：交换隐藏单元 → 损失曲面对称，两个等价的最小点 ----------
xs = np.linspace(-3, 3, 120)
w_true = (0.5, 2.5)
ys = np.tanh(w_true[0] * xs) + np.tanh(w_true[1] * xs) + rng.normal(0, 0.1, xs.size)
g = np.linspace(-1, 4, 241)
W1, W2 = np.meshgrid(g, g)
pred = np.tanh(W1[..., None] * xs) + np.tanh(W2[..., None] * xs)
loss = np.mean((pred - ys) ** 2, axis=-1)
fig, ax = plt.subplots(figsize=(3.3, 2.9))
cs = ax.contourf(W1, W2, np.log10(loss), levels=24, cmap=sp.SEQUENTIAL + '_r')
ax.contour(W1, W2, np.log10(loss), levels=12, colors='white', linewidths=0.3, linestyles='solid')
ax.plot(g, g, color='white', lw=0.8, ls='--')
ax.plot(*w_true, 'o', color=sp.ORANGE, ms=5, mec='k', mew=0.5)
ax.plot(w_true[1], w_true[0], 'o', color=sp.ORANGE, ms=5, mec='k', mew=0.5)
ax.annotate('最小点 A', (w_true[0], w_true[1]), xytext=(0.9, 3.5), color='white', fontsize=7,
            arrowprops=dict(arrowstyle='->', color='white', lw=0.6))
ax.annotate('最小点 B\n（交换两个单元）', (w_true[1], w_true[0]), xytext=(1.55, -0.75), color='white', fontsize=7,
            arrowprops=dict(arrowstyle='->', color='white', lw=0.6))
ax.set_xlabel('第 1 个隐藏单元的权重 $w_1$'); ax.set_ylabel('第 2 个隐藏单元的权重 $w_2$')
ax.grid(False)
cb = fig.colorbar(cs, ax=ax, shrink=0.85); cb.set_label('log$_{10}$ 均方误差')
sp.save(fig, ROOT / 'figures' / 'L01-symmetry')
