"""第 8 讲补充图：线性自编码器 = PCA，深度自编码器学到弯曲的流形；ELBO 的缺口（Gaussian q 拟合双峰后验）；
重参数化与得分函数估计量的方差。全部为模拟数据或数值积分。"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import sci_palette as sp
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import norm

sp.apply()
rng = np.random.default_rng(8)

# ---------- 图 1：PCA（线性自编码器）vs 深度自编码器 ----------
from sklearn.neural_network import MLPRegressor
n = 400
theta = rng.uniform(0.15 * np.pi, 0.85 * np.pi, n)
X = np.column_stack([np.cos(theta), np.sin(theta)]) * 2 + rng.normal(0, 0.08, (n, 2))
Xc = X - X.mean(0)
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
X_pca = X.mean(0) + np.outer(Xc @ Vt[0], Vt[0])
best = None
for seed in range(8):
    ae = MLPRegressor(hidden_layer_sizes=(32, 1, 32), activation='tanh', solver='lbfgs',
                      max_iter=8000, tol=1e-7, alpha=1e-4, random_state=seed).fit(Xc, Xc)
    mse = np.mean((ae.predict(Xc) - Xc) ** 2)
    if best is None or mse < best[0]:
        best = (mse, ae)
X_ae = X.mean(0) + best[1].predict(Xc)
mse_pca = np.mean((X_pca - X) ** 2)
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
for ax, R, col, title in [(axes[0], X_pca, sp.CONTRAST, f'(a) 线性自编码器 = PCA：重建均方误差 {mse_pca:.3f}'),
                          (axes[1], X_ae, sp.FOCAL, f'(b) 深度自编码器：重建均方误差 {best[0]:.3f}')]:
    ax.scatter(X[:, 0], X[:, 1], s=4, color=sp.LIGHT, zorder=1, label='数据')
    order = np.argsort(np.arctan2(R[:, 1] - X.mean(0)[1], R[:, 0] - X.mean(0)[0]))
    ax.scatter(R[:, 0], R[:, 1], s=3, color=col, zorder=2, label='重建（落在学到的一维流形上）')
    for i in rng.choice(n, 25, replace=False):
        ax.plot([X[i, 0], R[i, 0]], [X[i, 1], R[i, 1]], color=sp.CONTEXT, lw=0.4, zorder=1)
    ax.set_title(title, fontsize=8); ax.set_aspect('equal'); ax.set_xlabel('$x_1$')
axes[0].set_ylabel('$x_2$'); axes[0].legend(fontsize=6, loc='lower center')
sp.save(fig, ROOT / 'figures' / 'L08-autoencoder')
print('PCA mse', mse_pca, 'AE mse', best[0])

# ---------- 图 2：双峰后验与最优 Gaussian q ----------
# 模型：z ~ N(0,1)，x | z ~ N(z^2, 0.3^2)；观测 x* = 1.5，后验在 z ≈ ±1.2 两处
s_x, xstar = 0.3, 1.5
zg = np.linspace(-4, 4, 4001); dz = zg[1] - zg[0]
logjoint = norm.logpdf(zg) + norm.logpdf(xstar, zg ** 2, s_x)
logpx = np.log(np.sum(np.exp(logjoint)) * dz)
post = np.exp(logjoint - logpx)
def neg_elbo(par):
    m, ls = par; q = norm.pdf(zg, m, np.exp(ls))
    return -(np.sum(q * (logjoint - norm.logpdf(zg, m, np.exp(ls)))) * dz)
res = minimize(neg_elbo, [0.8, np.log(0.3)], method='Nelder-Mead', options={'xatol': 1e-6, 'fatol': 1e-9})
m_q, s_q = res.x[0], np.exp(res.x[1]); elbo = -res.fun
fig, ax = plt.subplots(figsize=(4.6, 2.6))
ax.fill_between(zg, post, color=sp.LIGHT, alpha=0.7, lw=0, label='真实后验 $p(z\\mid x^*)$')
ax.plot(zg, norm.pdf(zg, m_q, s_q), color=sp.FOCAL, lw=1.5, label=f'使 ELBO 最大的 Gaussian $q$（$\\mu={m_q:.2f},\\ \\sigma={s_q:.2f}$）')
ax.plot(zg, norm.pdf(zg), color=sp.INK2, lw=0.9, ls=':', label='先验 $p(z)$')
ax.set_xlim(-3, 3); ax.set_xlabel('潜变量 $z$'); ax.set_ylabel('密度')
ax.set_title(f'$\\ln p(x^*)={logpx:.3f}$，ELBO $={elbo:.3f}$，差 $=\\mathrm{{KL}}={logpx - elbo:.3f}$', fontsize=8)
ax.legend(fontsize=6, loc='upper left')
sp.save(fig, ROOT / 'figures' / 'L08-elbo-gap')
print('logpx', logpx, 'elbo', elbo, 'gap', logpx - elbo, 'q', m_q, s_q)

# ---------- 图 3：重参数化 vs 得分函数估计量 ----------
# 目标：d/dmu E_{z~N(mu,1)}[z^2] = 2 mu
mus = np.linspace(0, 3, 13); S = 200000
sd_path, sd_score = [], []
for mu in mus:
    eps = rng.normal(0, 1, S); z = mu + eps
    sd_path.append(np.std(2 * z)); sd_score.append(np.std(z ** 2 * (z - mu)))
mu0 = 2.0; eps = rng.normal(0, 1, 20000); z = mu0 + eps
g_path = 2 * z; g_score = z ** 2 * (z - mu0)
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
ax = axes[0]
bins = np.linspace(-8, 35, 101)
ax.hist(g_score, bins=bins, density=True, color=sp.CONTRAST, alpha=0.6, label='得分函数估计量 $f(z)\\,\\partial_\\mu\\ln q$')
ax.hist(g_path, bins=bins, density=True, color=sp.FOCAL, alpha=0.7, label='重参数化估计量 $\\partial_\\mu f(\\mu+\\varepsilon)$')
ax.axvline(2 * mu0, color=sp.INK, lw=0.9, ls='--')
ax.text(2 * mu0 + 0.8, 0.17, '真值 4', fontsize=6.5)
ax.set_xlabel('单个样本给出的梯度估计'); ax.set_ylabel('密度')
ax.set_xlim(-8, 35)
ax.set_title(f'(a) $\\mu={mu0:g}$ 时两种估计量的分布', fontsize=8)
ax.legend(fontsize=5.8, loc='upper right')
ax = axes[1]
ax.plot(mus, sd_score, 'o-', color=sp.CONTRAST, ms=3, lw=1.2, label='得分函数估计量')
ax.plot(mus, sd_path, 'o-', color=sp.FOCAL, ms=3, lw=1.2, label='重参数化估计量')
ax.plot(mus, np.sqrt(mus ** 4 + 14 * mus ** 2 + 15), color=sp.INK2, lw=0.8, ls=':', label='理论值 $\\sqrt{\\mu^4+14\\mu^2+15}$')
ax.set_xlabel('$\\mu$'); ax.set_ylabel('单样本估计的标准差')
ax.set_title('(b) 标准差随 $\\mu$ 的变化', fontsize=8)
ax.legend(fontsize=6.5)
sp.save(fig, ROOT / 'figures' / 'L08-reparam')
print('mu=2 sd path', np.std(g_path), 'score', np.std(g_score))
