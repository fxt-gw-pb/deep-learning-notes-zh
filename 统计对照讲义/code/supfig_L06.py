"""第 6 讲补充图：注意力矩阵 = 核平滑的平滑矩阵；RNN 的记忆按几何级数衰减；正弦位置编码只依赖相对位置。全部为模拟或解析计算。"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply()
rng = np.random.default_rng(6)

# ---------- 图 1：点积注意力 = 核平滑 ----------
N = 60
x = np.sort(rng.uniform(0, 1, N))
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.35, N)
emb = lambda u: np.column_stack([np.cos(np.pi * u), np.sin(np.pi * u)])   # 单位长度的二维“键/查询”向量
K = emb(x)                                                              # 键
xg = np.linspace(0, 1, 200)
def attend(Q, beta):
    L = beta * Q @ K.T                                                  # 点积，再乘以 1/温度
    A = np.exp(L - L.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
    return A
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.4), gridspec_kw={'width_ratios': [1, 1, 1.5]})
for ax, beta, title in [(axes[0], 8, '(a) 温度高（$\\beta=8$）'), (axes[1], 120, '(b) 温度低（$\\beta=120$）')]:
    A = attend(K, beta)
    ax.imshow(A, cmap=sp.SEQUENTIAL, vmin=0, vmax=A.max())
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel('键（被看的位置 $m$）'); ax.set_ylabel('查询（输出位置 $n$）')
    ax.text(0.97, 0.03, f'迹 = {np.trace(A):.1f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5, color=sp.INK, bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
ax = axes[2]
ax.scatter(x, y, s=6, color=sp.CONTEXT, zorder=1, label='数据（值 $v_m=y_m$）')
for beta, col, ls in [(8, sp.CONTRAST, '-'), (120, sp.FOCAL, '-')]:
    ax.plot(xg, attend(emb(xg), beta) @ y, color=col, lw=1.4, ls=ls, label=f'注意力输出，$\\beta={beta}$')
ax.plot(xg, np.sin(2 * np.pi * xg), color=sp.INK2, lw=0.8, ls=':', label='真实函数')
ax.set_title('(c) 注意力输出就是核平滑'); ax.set_xlabel('位置 $x$')
ax.legend(fontsize=5.8, loc='lower left')
sp.save(fig, ROOT / 'figures' / 'L06-attention-smoother')

# ---------- 图 2：RNN 中远处输入的影响 φ^k ----------
k = np.arange(0, 61)
fig, ax = plt.subplots(figsize=(4.4, 2.6))
for phi, col in [(1.1, sp.CONTRAST), (1.0, sp.INK2), (0.9, sp.ORANGE), (0.5, sp.GREEN)]:
    ax.plot(k, phi ** k, color=col, lw=1.4, label=f'$\\phi={phi}$')
ax.axhline(1, color=sp.CONTEXT, lw=0.6)
ax.set_yscale('log'); ax.set_ylim(1e-6, 1e3)
from matplotlib.ticker import FuncFormatter, NullFormatter
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel('间隔步数 $k$'); ax.set_ylabel('$\\partial z_n/\\partial x_{n-k}=\\phi^k$（对数轴）')
ax.set_title('线性 RNN：$k$ 步之前的输入对当前状态的影响')
ax.legend(fontsize=6.5, loc='lower left', ncol=2)
sp.save(fig, ROOT / 'figures' / 'L06-rnn-memory')

# ---------- 图 3：正弦位置编码 ----------
D, Npos = 64, 100
n = np.arange(Npos)[:, None]; i = np.arange(D // 2)[None, :]
L = 10000.0
R = np.zeros((Npos, D))
R[:, 0::2] = np.sin(n / L ** (2 * i / D)); R[:, 1::2] = np.cos(n / L ** (2 * i / D))
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
ax = axes[0]
im = ax.imshow(R, cmap=sp.DIVERGING, vmin=-1, vmax=1, aspect='auto')
ax.set_xlabel('编码向量的分量 $i$（越往右频率越低）'); ax.set_ylabel('位置 $n$'); ax.grid(False)
ax.set_title('(a) 位置编码矩阵（$D=64$）')
ax = axes[1]
for n0, col, lw, ls in [(10, sp.FOCAL, 3.0, '-'), (40, sp.ORANGE, 1.6, '--'), (70, sp.GREEN, 1.0, ':')]:
    m = np.arange(Npos)
    ax.plot(m - n0, R[m] @ R[n0], color=col, lw=lw, ls=ls, label=f'以位置 {n0} 为基准')
ax.set_xlim(-60, 60)
ax.set_xlabel('相对位置 $m-n$'); ax.set_ylabel('$\\mathbf{r}_m^{T}\\mathbf{r}_n$')
ax.set_title('(b) 内积只取决于相对位置')
ax.legend(fontsize=6.5)
sp.save(fig, ROOT / 'figures' / 'L06-position')
