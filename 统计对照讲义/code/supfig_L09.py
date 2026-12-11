"""第 9 讲补充图：一维扩散的前向过程；去噪回归学到的就是 Tweedie 公式里的后验均值（等价于得分）；
用精确的后验均值做反向采样；分类器引导 = 给似然加幂。数据分布是已知的两成分 Gaussian 混合，全部为模拟或解析计算。"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import sci_palette as sp
import matplotlib.pyplot as plt
from scipy.stats import norm

sp.apply()
rng = np.random.default_rng(9)

pis, mus, ss = np.array([0.4, 0.6]), np.array([-1.5, 1.2]), np.array([0.25, 0.35])
def sample_x(n):
    k = rng.choice(2, n, p=pis); return rng.normal(mus[k], ss[k]), k
T = 200
betas = np.linspace(1e-4, 0.05, T)
alphas = np.cumprod(1 - betas)                      # Bishop 的 α_t（累乘）
def marg_pdf(z, a):                                 # q(z_t)：仍是两成分混合
    return sum(p * norm.pdf(z, np.sqrt(a) * m, np.sqrt(a * s ** 2 + 1 - a)) for p, m, s in zip(pis, mus, ss))
def post_mean_x(z, a, pi=pis):                      # E[x | z_t]
    w = np.array([p * norm.pdf(z, np.sqrt(a) * m, np.sqrt(a * s ** 2 + 1 - a)) for p, m, s in zip(pi, mus, ss)])
    w = w / w.sum(0)
    mk = np.array([m + np.sqrt(a) * s ** 2 / (a * s ** 2 + 1 - a) * (z - np.sqrt(a) * m) for m, s in zip(mus, ss)])
    return (w * mk).sum(0)

# ---------- 图 1：前向过程 ----------
zg = np.linspace(-4, 4, 600)
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw={'width_ratios': [1.3, 1]})
ax = axes[0]
x0, _ = sample_x(12)
paths = np.zeros((T + 1, 12)); paths[0] = x0
for t in range(T):
    paths[t + 1] = np.sqrt(1 - betas[t]) * paths[t] + np.sqrt(betas[t]) * rng.normal(0, 1, 12)
ax.plot(np.arange(T + 1), paths, color=sp.FOCAL, lw=0.6, alpha=0.8)
ax.set_xlabel('步数 $t$'); ax.set_ylabel('$z_t$')
ax.set_title('(a) 12 条加噪轨迹：从两个峰出发，逐渐混在一起', fontsize=8)
ax = axes[1]
cols = sp.ordinal(5)
for c, t in zip(cols, [0, 20, 50, 100, 199]):
    a = 1.0 if t == 0 else alphas[t]
    lab = '$t=0$（数据分布）' if t == 0 else f'$t={t + 1}$，$\\alpha_t={a:.2f}$'
    ax.plot(zg, marg_pdf(zg, a) if t > 0 else marg_pdf(zg, 1.0), color=c, lw=1.2, label=lab)
ax.plot(zg, norm.pdf(zg), color=sp.INK, lw=0.8, ls=':', label='$\\mathcal{N}(0,1)$')
ax.set_xlabel('$z$'); ax.set_ylabel('$q(z_t)$ 的密度'); ax.set_ylim(0, 1.0)
ax.set_title('(b) 边际分布逐渐变成标准正态', fontsize=8)
ax.legend(fontsize=5.6, loc='upper left')
sp.save(fig, ROOT / 'figures' / 'L09-forward')

# ---------- 图 2：去噪回归 = 后验均值（Tweedie） ----------
t_mid = 60; a = alphas[t_mid]
n = 4000
x, _ = sample_x(n); eps = rng.normal(0, 1, n)
z = np.sqrt(a) * x + np.sqrt(1 - a) * eps
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
reg = make_pipeline(SplineTransformer(n_knots=20, degree=3), RidgeCV(alphas=np.logspace(-4, 2, 20))).fit(z[:, None], x)
zz = np.linspace(-2.5, 2.5, 400)
xhat_true = post_mean_x(zz, a)
xhat_reg = reg.predict(zz[:, None])
dz = zz[1] - zz[0]
score = np.gradient(np.log(marg_pdf(zz, a)), dz)
tweedie = (zz + (1 - a) * score) / np.sqrt(a)
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
ax = axes[0]
idx = rng.choice(n, 800, replace=False)
ax.scatter(z[idx], x[idx], s=3, color=sp.LIGHT, label='模拟的 $(z_t, x)$ 对')
ax.plot(zz, xhat_reg, color=sp.CONTRAST, lw=1.6, label='样条回归：由 $z_t$ 预测 $x$')
ax.plot(zz, tweedie, color=sp.FOCAL, lw=1.2, ls='--', label='Tweedie 公式（由真实得分算出）')
ax.set_xlabel(f'带噪观测 $z_t$（$t={t_mid + 1}$，$\\alpha_t={a:.2f}$）'); ax.set_ylabel('原始数据 $x$')
ax.set_title('(a) 去噪就是回归，回归函数就是后验均值', fontsize=8)
ax.legend(fontsize=5.8, loc='upper left')
ax = axes[1]
ax.plot(zz, score, color=sp.FOCAL, lw=1.4, label='真实得分 $\\nabla_z\\ln q(z_t)$')
ax.plot(zz, (np.sqrt(a) * xhat_reg - zz) / (1 - a), color=sp.CONTRAST, lw=1.2, ls='--', label='由回归函数反推的得分')
ax.plot(zz, marg_pdf(zz, a) * 4, color=sp.LIGHT, lw=1.0, label='$q(z_t)$（放大 4 倍）')
ax.axhline(0, color=sp.CONTEXT, lw=0.6)
ax.set_xlabel('$z_t$'); ax.set_title('(b) 得分指向密度高的地方', fontsize=8)
ax.legend(fontsize=5.8, loc='lower left')
sp.save(fig, ROOT / 'figures' / 'L09-tweedie')
print('回归与真实后验均值的最大差', np.max(np.abs(xhat_reg - xhat_true)[(zz > -2) & (zz < 2)]))

# ---------- 图 3：反向采样（用精确的后验均值）与分类器引导 ----------
def reverse_sample(m, pi=pis):
    zt = rng.normal(0, 1, m)
    for t in range(T - 1, 0, -1):
        a_t, a_prev, b = alphas[t], alphas[t - 1], betas[t]
        xh = post_mean_x(zt, a_t, pi)
        mean = ((1 - a_prev) * np.sqrt(1 - b) * zt + np.sqrt(a_prev) * b * xh) / (1 - a_t)   # Bishop 式 (20.16)
        zt = mean + np.sqrt(b) * rng.normal(0, 1, m)                                         # Bishop 式 (20.41)
    return post_mean_x(zt, alphas[0], pi)
samp = reverse_sample(20000)
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
ax = axes[0]
xg = np.linspace(-3, 3, 500)
ax.hist(samp, bins=120, range=(-3, 3), density=True, color=sp.FOCAL, alpha=0.6, label='反向过程生成的 20000 个样本')
ax.plot(xg, marg_pdf(xg, 1.0), color=sp.INK, lw=1.0, label='数据分布')
ax.set_xlabel('$x$'); ax.set_ylabel('密度'); ax.set_title('(a) 从纯噪声出发，逐步去噪', fontsize=8)
ax.legend(fontsize=6, loc='upper left')
ax = axes[1]
p_c1 = lambda x_: 1 / (1 + np.exp(-2 * (x_ - 1.2)))                             # 一个“软”的分类器 p(c | x)，c 表示“x 偏大”
for lam, col in [(0, sp.CONTEXT), (1, sp.FOCAL), (4, sp.CONTRAST)]:
    dens = marg_pdf(xg, 1.0) * p_c1(xg) ** lam
    dens /= np.trapezoid(dens, xg)
    ax.plot(xg, dens, color=col, lw=1.3, label=f'$\\lambda={lam}$')
ax.set_xlim(-3, 3)
ax.plot(xg, p_c1(xg) * 0.5, color=sp.LIGHT, lw=0.9, ls=':', label='分类器 $p(c\\mid x)$（乘 0.5）')
ax.set_xlabel('$x$'); ax.set_title('(b) 引导：$p(x)\\,p(c\\mid x)^{\\lambda}$', fontsize=8)
ax.legend(fontsize=6, loc='upper left')
sp.save(fig, ROOT / 'figures' / 'L09-reverse')
print('样本中右峰比例', np.mean(samp > 0), '目标', pis[1])
