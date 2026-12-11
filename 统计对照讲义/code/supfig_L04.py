"""第 4 讲补充图：卷积 = 带状 Toeplitz 权重矩阵；一维卷积的平滑核与差分核、等变与不变。全部为模拟数据。"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import sci_palette as sp
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

sp.apply()
rng = np.random.default_rng(4)

# ---------- 图 1：三种权重矩阵 ----------
D, K = 12, 3
full = rng.normal(0, 1, (D, D))
local = np.zeros((D, D)); conv = np.zeros((D, D))
kern = np.array([0.8, -1.2, 0.5])
for i in range(D):
    for k, off in enumerate(range(-1, 2)):
        j = i + off
        if 0 <= j < D:
            local[i, j] = rng.normal(0, 1)
            conv[i, j] = kern[k]
mats = [(full, f'(a) 全连接：{D*D} 个权重', '像“非结构化”协方差'),
        (local, f'(b) 局部连接：{3*D-2} 个权重', '像“带状”协方差'),
        (conv, f'(c) 卷积：{K} 个权重', '像“带状 Toeplitz”协方差')]
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5))
vmax = 2.2
for ax, (M, title, sub) in zip(axes, mats):
    show = np.where(M == 0, np.nan, M)
    ax.imshow(np.zeros_like(M), cmap='Greys', vmin=0, vmax=1)
    im = ax.imshow(show, cmap=sp.DIVERGING, norm=TwoSlopeNorm(0, -vmax, vmax))
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(f'输入位置 $j$\n{sub}', fontsize=7)
    ax.grid(False)
axes[0].set_ylabel('输出位置 $i$')
sp.save(fig, ROOT / 'figures' / 'L04-weight-matrix')

# ---------- 图 2：一维卷积：平滑核、差分核；等变与不变 ----------
T = 120
t = np.arange(T)
def signal(shift=0):
    s = 0.9 * np.exp(-((t - 35 - shift) / 5.0) ** 2) + 0.7 * (t >= 80 + shift)
    return s
noise = rng.normal(0, 0.08, T)
x = signal() + noise
x_s = signal(12) + np.roll(noise, 12)
k_smooth = np.ones(7) / 7
k_diff = np.array([-1, -1, -1, 0, 1, 1, 1]) / 3
conv = lambda v, k: np.convolve(np.pad(v, len(k) // 2, mode='edge'), k[::-1], mode='valid')   # 互相关；两端用边缘值填充
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
ax = axes[0]
ax.plot(t, x, color=sp.LIGHT, lw=0.9, label='输入 $x$')
ax.plot(t, conv(x, k_smooth), color=sp.FOCAL, lw=1.3, label='平滑核：移动平均')
ax.plot(t, conv(x, k_diff), color=sp.CONTRAST, lw=1.3, label='差分核：找变化')
ax.set_title('(a) 同一输入，两个卷积核，两张特征图')
ax.set_xlabel('位置'); ax.legend(fontsize=6, loc='upper left')
ax = axes[1]
d0, d1 = conv(x, k_diff), conv(x_s, k_diff)
ax.plot(t, d0, color=sp.CONTRAST, lw=1.2, label='原输入的差分特征图')
ax.plot(t, d1, color=sp.ORANGE, lw=1.2, ls='--', label='输入右移 12 格后的差分特征图')
i0, i1 = np.argmax(d0), np.argmax(d1)
ax.annotate('', xy=(i1, d1[i1] + 0.08), xytext=(i0, d0[i0] + 0.08),
            arrowprops=dict(arrowstyle='->', color=sp.INK2, lw=0.8))
ax.text(i1 + 3, d1[i1] + 0.02, '整体右移\n12 格（等变）', ha='left', fontsize=6.3, color=sp.INK2)
ax.text(58, -0.5, f'全局最大值：{d0.max():.3f} 与 {d1.max():.3f}\n（全局最大池化后几乎不变：不变性）', fontsize=6.3, color=sp.INK2)
ax.set_title('(b) 平移输入：特征图跟着平移')
ax.set_xlabel('位置'); ax.legend(fontsize=6, loc='upper left')
sp.save(fig, ROOT / 'figures' / 'L04-conv1d')
