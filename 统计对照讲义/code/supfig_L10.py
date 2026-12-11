"""第 10 讲补充图：随机标签也能被记住；梯度下降的稳定性条件偏爱平坦的最小值；图上的反复平均（过度平滑）。
数据：sklearn 自带的手写数字（8x8，1797 张）和模拟数据。"""
import sys, warnings
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import sci_palette as sp
import matplotlib.pyplot as plt

sp.apply()
warnings.filterwarnings('ignore')
rng = np.random.default_rng(10)

# ---------- 图 1：随机标签 ----------
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
X, y = load_digits(return_X_y=True)
idx = rng.permutation(len(y)); X, y = X[idx], y[idx]
Xtr, ytr, Xte, yte = X[:1000], y[:1000], X[1000:], y[1000:]
sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
E = 300
curves = {}
for frac in [0.0, 0.5, 1.0]:
    yn = ytr.copy()
    flip = rng.random(len(yn)) < frac
    yn[flip] = rng.integers(0, 10, flip.sum())
    clf = MLPClassifier(hidden_layer_sizes=(512,), alpha=1e-6, batch_size=50, learning_rate_init=1e-3, random_state=0)
    tr, te = [], []
    for e in range(E):
        clf.partial_fit(Xtr, yn, classes=np.arange(10))
        tr.append(clf.score(Xtr, yn)); te.append(clf.score(Xte, yte))
    curves[frac] = (np.array(tr), np.array(te))
    print(f'随机比例 {frac}: 训练准确率 {tr[-1]:.3f} 测试准确率 {te[-1]:.3f} 达到 99% 训练准确率的轮数',
          int(np.argmax(np.array(tr) >= 0.99)) + 1 if max(tr) >= 0.99 else None)
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
cols = {0.0: sp.FOCAL, 0.5: sp.ORANGE, 1.0: sp.CONTRAST}
names = {0.0: '真实标签', 0.5: '一半标签随机打乱', 1.0: '全部标签随机'}
for frac in curves:
    axes[0].plot(np.arange(1, E + 1), curves[frac][0], color=cols[frac], lw=1.4, label=names[frac])
    axes[1].plot(np.arange(1, E + 1), curves[frac][1], color=cols[frac], lw=1.4, label=names[frac])
from matplotlib.ticker import FuncFormatter, NullFormatter
for ax in axes:
    ax.set_xscale('log'); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}')); ax.xaxis.set_minor_formatter(NullFormatter())
axes[0].set_ylabel('训练集准确率（对所给标签）'); axes[0].set_title('(a) 三种标签最后都被完全记住', fontsize=8)
axes[1].axhline(0.1, color=sp.CONTEXT, lw=0.8, ls=':'); axes[1].text(20, 0.15, '瞎猜 = 0.1', fontsize=6, color=sp.INK2)
axes[1].set_ylabel('测试集准确率（对真实标签）'); axes[1].set_title('(b) 泛化能力取决于标签里有没有规律', fontsize=8)
for ax in axes:
    ax.set_xlabel('训练轮数（对数轴）'); ax.set_ylim(0, 1.03)
axes[1].legend(fontsize=6.5, loc='center right')
sp.save(fig, ROOT / 'figures' / 'L10-random-labels')

# ---------- 图 2：平坦与尖锐的最小值 ----------
# 两个二次型的“软最小”：每个最小值附近几乎就是二次函数，曲率分别为 c1、c2
c1, w1, d1 = 50.0, -1.0, 1.2      # 尖锐、更深
c2, w2, d2 = 2.5, 1.5, 1.0        # 平坦、稍浅
tau = 0.05
def parts(w):
    q1 = 0.5 * c1 * (w - w1) ** 2 - d1; q2 = 0.5 * c2 * (w - w2) ** 2 - d2
    m = np.minimum(q1, q2); e1, e2 = np.exp(-(q1 - m) / tau), np.exp(-(q2 - m) / tau)
    return q1, q2, m, e1, e2
def L(w):
    q1, q2, m, e1, e2 = parts(w); return m - tau * np.log(e1 + e2)
def dL(w):
    q1, q2, m, e1, e2 = parts(w); r = e1 / (e1 + e2)
    return r * c1 * (w - w1) + (1 - r) * c2 * (w - w2)
from matplotlib.ticker import FuncFormatter, NullFormatter
fmt = FuncFormatter(lambda v, _: f'{v:g}')
etas = np.geomspace(0.005, 0.5, 30)
starts = np.linspace(w1 - 0.3, w1 + 0.3, 400)          # 都从尖锐最小值附近出发
stay, flat = [], []
for eta in etas:
    w = starts.copy()
    for _ in range(3000):
        w = np.clip(w - eta * (dL(w) + 0.1 * rng.normal(0, 1, w.size)), -6, 6)   # 带一点噪声的梯度，模仿小批量
    stay.append(np.mean(np.abs(w - w1) < 0.3)); flat.append(np.mean(np.abs(w - w2) < 0.8))
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
ax = axes[0]
wg = np.linspace(-2.2, 3.5, 800)
ax.plot(wg, L(wg), color=sp.INK, lw=1.4)
ax.annotate(f'尖锐、更深\n曲率 {c1:.0f}', xy=(w1, -d1), xytext=(-2.3, 0.0), fontsize=6.5,
            arrowprops=dict(arrowstyle='->', color=sp.CONTRAST), color=sp.CONTRAST)
ax.annotate(f'平坦、稍浅\n曲率 {c2:.1f}', xy=(w2, -d2), xytext=(1.05, 0.4), fontsize=6.5,
            arrowprops=dict(arrowstyle='->', color=sp.FOCAL), color=sp.FOCAL)
ax.set_ylim(-1.4, 3); ax.set_xlabel('参数 $w$'); ax.set_ylabel('训练损失')
ax.set_title('(a) 一维损失函数的两个最小值', fontsize=8)
ax = axes[1]
ax.plot(etas, stay, 'o-', ms=2.5, color=sp.CONTRAST, lw=1.2, label='留在尖锐最小值')
ax.plot(etas, flat, 'o-', ms=2.5, color=sp.FOCAL, lw=1.2, label='最后到了平坦最小值')
ax.axvline(2 / c1, color=sp.CONTRAST, ls='--', lw=0.8)
ax.text(2 / c1 * 1.1, 0.62, f'$2/{c1:.0f}={2 / c1:.2f}$', fontsize=6.5, color=sp.CONTRAST)
ax.set_xscale('log'); ax.xaxis.set_major_formatter(fmt); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(-0.03, 1.03)
ax.set_xlabel('学习率 $\\eta$（对数轴）'); ax.set_ylabel('400 个起点中的比例')
ax.set_title('(b) 都从尖锐最小值附近出发', fontsize=8)
ax.legend(fontsize=6.5, loc='center right', bbox_to_anchor=(1.0, 0.35))
sp.save(fig, ROOT / 'figures' / 'L10-flat-minima')
print('2/c1', 2 / c1, '2/c2', 2 / c2)
for e, a, b in zip(etas[::3], stay[::3], flat[::3]): print(f'eta {e:.4f} stay {a:.2f} flat {b:.2f}')

# ---------- 图 3：过度平滑 ----------
n = 40
yy, xx = np.mgrid[0:n, 0:n]
lab = np.zeros((n, n), int)
for cx, cy, r in [(10, 12, 7), (28, 27, 8), (30, 8, 5)]:
    lab[(xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2] = 1
N = n * n
from scipy.sparse import lil_matrix, identity, diags
A = lil_matrix((N, N))
for i in range(n):
    for j in range(n):
        k = i * n + j
        for di, dj in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            ii, jj = i + di, j + dj
            if 0 <= ii < n and 0 <= jj < n:
                A[k, ii * n + jj] = 1
A = A.tocsr() + identity(N, format='csr')
P = diags(1 / np.asarray(A.sum(1)).ravel()) @ A          # 含自身的邻居平均（行和为 1）
x0 = lab.ravel() + rng.normal(0, 1.2, N)
ks = np.unique(np.round(np.geomspace(1, 3000, 40)).astype(int)); ks = np.r_[0, ks]
acc, snaps = [], {}
h = x0.copy(); done = 0
for k in ks:
    for _ in range(k - done): h = P @ h
    done = k
    acc.append(np.mean((h > 0.5) == lab.ravel()))
    snaps[k] = h.copy()
acc = np.array(acc); kbest = ks[np.argmax(acc)]
fig = plt.figure(figsize=(6.8, 2.3))
gs = fig.add_gridspec(1, 4, width_ratios=[1.5, 1, 1, 1], wspace=0.35)
ax = fig.add_subplot(gs[0])
ax.plot(np.maximum(ks, 0.5), acc, 'o-', ms=2.5, color=sp.FOCAL, lw=1.2)
ax.axhline(1 - lab.mean(), color=sp.CONTEXT, ls=':', lw=0.8)
ax.text(0.6, 1 - lab.mean() - 0.02, '全判为多数类', fontsize=6, color=sp.INK2)
ax.set_xscale('log'); ax.xaxis.set_major_formatter(fmt); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlabel('平均的次数 $k$（层数）'); ax.set_ylabel('节点分类准确率')
ax.set_title('(a) 先升后降', fontsize=8)
for j, k in enumerate([0, kbest, ks[-1]]):
    ax = fig.add_subplot(gs[j + 1])
    ax.imshow(snaps[k].reshape(n, n), cmap='viridis', vmin=-0.5, vmax=1.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(f'({"bcd"[j]}) $k={k}$', fontsize=8)
sp.save(fig, ROOT / 'figures' / 'L10-oversmoothing')
print('准确率 k=0', acc[0], '最好 k', kbest, acc.max(), '最后', ks[-1], acc[-1], '多数类比例', 1 - lab.mean())
