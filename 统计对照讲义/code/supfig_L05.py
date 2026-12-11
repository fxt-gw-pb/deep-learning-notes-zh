"""第 5 讲补充图：交叉熵与 soft Dice 的最优预测（边界不确定时）；转置卷积的覆盖次数与棋盘格；多尺度重建与跳跃连接。全部为模拟或解析计算。"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply()
rng = np.random.default_rng(5)

# ---------- 图 1：边界不确定时，两种损失的“最优预测” ----------
n = 80
r = np.arange(n)
p_true = np.clip(1 - (r - 25) / 30, 0, 1)            # 0–25 处确定是前景，25–55 渐变，之后确定是背景
p_true = np.where(r < 25, 1.0, p_true)
S = 4000
Y = rng.binomial(1, p_true, size=(S, n)).astype(float)   # 每次“勾画”是一组独立的伯努利标签
def neg_dice(z):
    p = 1 / (1 + np.exp(-z))
    inter = Y @ p; denom = p.sum() + Y.sum(1)
    d = 2 * inter / denom
    # 梯度
    dd_dp = (2 * Y * denom[:, None] - 2 * inter[:, None]) / denom[:, None] ** 2
    g = -(dd_dp.mean(0)) * p * (1 - p)
    return -d.mean(), g
res = minimize(neg_dice, np.zeros(n), jac=True, method='L-BFGS-B', options={'maxiter': 2000})
p_dice = 1 / (1 + np.exp(-res.x))
p_ce = p_true.copy()                                   # 交叉熵的期望损失在 p̂ = p* 处最小（恰当评分规则）
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
ax = axes[0]
ax.fill_between(r, 0, p_true, color=sp.LIGHT, alpha=0.5, lw=0, label='真实概率 $\\pi$')
ax.plot(r, p_ce, color=sp.FOCAL, lw=1.6, label='期望交叉熵最小：$y=\\pi$')
ax.plot(r, p_dice, color=sp.CONTRAST, lw=1.6, label='期望 soft Dice 最大')
ax.set_xlabel('位置（穿过目标边界的一维截面）'); ax.set_ylabel('预测为前景的概率')
ax.set_title('(a) 最优预测')
ax.legend(fontsize=6, loc='lower left')
ax = axes[1]
vols = [('真实期望大小', p_true.sum(), sp.CONTEXT), ('交叉熵', p_ce.sum(), sp.FOCAL),
        ('soft Dice', p_dice.sum(), sp.CONTRAST)]
ax.barh([v[0] for v in vols][::-1], [v[1] for v in vols][::-1], color=[v[2] for v in vols][::-1], height=0.6)
for i, v in enumerate(vols[::-1]):
    ax.text(v[1] + 0.5, i, f'{v[1]:.1f}', va='center', fontsize=7)
ax.set_xlabel('前景大小（预测概率之和，像素数）'); ax.set_title('(b) 由预测得到的前景大小')
ax.set_xlim(0, 52); ax.grid(axis='y', visible=False)
sp.save(fig, ROOT / 'figures' / 'L05-dice-ce')
p_hat = 1 / (1 + np.exp(-res.x)); Dstar = -res.fun
step = np.argmax(p_hat < 0.5)
print('Dice 最优体积', p_dice.sum(), '真实', p_true.sum(), '期望 Dice', Dstar,
      'D*/2', Dstar / 2, '台阶两侧真实概率', p_true[step - 1], p_true[step])

# ---------- 图 2：转置卷积的覆盖次数 → 棋盘格 ----------
def coverage(n_in, k, s):
    n_out = (n_in - 1) * s + k
    c = np.zeros(n_out)
    for i in range(n_in):
        c[i * s:i * s + k] += 1
    return c
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3), gridspec_kw={'width_ratios': [1.6, 1, 1]})
ax = axes[0]
c3 = coverage(8, 3, 2); c4 = coverage(8, 4, 2)
ax.step(np.arange(len(c3)), c3, where='mid', color=sp.CONTRAST, lw=1.3, label='核宽 3、步长 2')
ax.step(np.arange(len(c4)), c4 + 0.04, where='mid', color=sp.FOCAL, lw=1.3, label='核宽 4、步长 2')
ax.set_ylim(0, 2.6); ax.set_yticks([0, 1, 2])
ax.set_xlabel('输出位置'); ax.set_ylabel('被几个输入“覆盖”')
ax.set_title('(a) 一维：覆盖次数')
ax.legend(fontsize=6, loc='lower center')
for ax, c, title in [(axes[1], c3, '(b) 核宽 3：棋盘格'), (axes[2], c4, '(c) 核宽 4：内部均匀')]:
    M = np.outer(c, c)[2:-2, 2:-2]
    ax.imshow(M, cmap=sp.SEQUENTIAL, vmin=0, vmax=4)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
sp.save(fig, ROOT / 'figures' / 'L05-checkerboard')

# ---------- 图 3：多尺度：只用瓶颈重建 vs 逐级加回跳跃连接的细节 ----------
T = 128
t = np.arange(T)
x = 0.3 * np.sin(2 * np.pi * t / 128) + 0.8 * (t >= 40) - 0.8 * (t >= 90) + 0.9 * ((t >= 62) & (t < 66))
levels = [x]
for _ in range(4):                                     # 每级两两平均、长度减半（类似 2 倍平均池化）
    levels.append(levels[-1].reshape(-1, 2).mean(1))
up = lambda v: np.repeat(v, 2)                          # 最近邻上采样
details = [levels[l] - up(levels[l + 1]) for l in range(4)]   # 每一级“跳跃”送过去的细节
def recon(n_skip):
    v = levels[4]
    for l in range(3, -1, -1):
        v = up(v)
        if l >= 4 - n_skip:
            v = v + details[l]
    return v
fig, ax = plt.subplots(figsize=(6.8, 2.4))
ax.plot(t, x, color=sp.LIGHT, lw=3.0, label='输入')
ax.plot(t, recon(0), color=sp.CONTRAST, lw=1.2, label='只用瓶颈（缩小 16 倍）再放大')
ax.plot(t, recon(2), color=sp.ORANGE, lw=1.2, ls='--', label='加回两级较粗的跳跃细节')
ax.plot(t, recon(4) + 0.02, color=sp.FOCAL, lw=1.2, label='加回全部四级（重建完整）')
ax.set_xlabel('位置'); ax.set_title('瓶颈只保留粗轮廓，窄峰和边缘要靠跳跃连接送回')
ax.legend(fontsize=6, loc='upper left')
ax.set_ylim(-0.6, 2.3)
sp.save(fig, ROOT / 'figures' / 'L05-multiscale')
