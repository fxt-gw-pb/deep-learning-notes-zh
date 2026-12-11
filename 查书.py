#!/usr/bin/env python3
"""查书：在两本中译本的 Markdown 版（书库/）里按编号、页码或问题定位。不建数据库，每次直接扫文件，改完书库立即生效。

  python3 查书.py 图6.15            # 图、式、表、节、页（印刷页）、习题、算法；默认 Bishop
  python3 查书.py P图3.5            # 前缀 P = Prince，B = Bishop
  python3 查书.py 注意力 为什么 除以根号d   # 其余输入按内容搜索，两本书 + 导读讲义一起搜
  python3 查书.py 原页 B168          # 把扫描原页渲染成 PNG（核对公式、看图）
  选项：--en 附英文版同编号内容   -n 8 搜索条数   -b B|P 只查一本   --full 不截断
"""
import sys, re, os, glob, math, subprocess, tempfile
ROOT = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(ROOT, '书库')
BOOK = {'B': 'Bishop', 'P': 'Prince'}
PDF = {'B': ('教材/Bishop-Bishop_深度学习-基础与概念_中译本.pdf', 30),
       'P': ('教材/Prince_理解深度学习_中译本.pdf', 23)}
PM = re.compile(r'<!--p(\d+)-->')


def natkey(path):
    return [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', path)]


def load(base):
    """返回块列表：dict(file, line, end, text, page, head, h1)"""
    out = []
    for f in sorted(glob.glob(os.path.join(base, '**', '*.md'), recursive=True), key=natkey):
        if os.path.basename(f).startswith('00_'):
            continue
        lines = open(f, encoding='utf-8').read().split('\n')
        page = h1 = head = None
        i = 0
        while i < len(lines):
            if not lines[i].strip():
                i += 1
                continue
            j = i
            while j < len(lines) and lines[j].strip():
                j += 1
            txt = '\n'.join(lines[i:j])
            m = PM.match(txt)
            if m:
                page = int(m.group(1))
            t = re.search(r'^(#{1,3}) (.+)$', txt, re.M)
            if t:
                if t.group(1) == '#':
                    h1 = t.group(2)
                head = t.group(2)
            if page is None:
                m = re.search(r'印刷页 (\d+)', txt)
                if m:
                    page = int(m.group(1))
            out.append(dict(file=f, line=i + 1, end=j, text=txt, page=page, head=head, h1=h1))
            ms = PM.findall(txt)
            if ms:
                page = int(ms[-1])
            i = j
    return out


def rel(f):
    return os.path.relpath(f, ROOT)


def where(b, bk):
    off = PDF[bk][1]
    p = f'，第 {b["page"]} 页（PDF 第 {b["page"] + off} 页）' if b['page'] else ''
    return f'{rel(b["file"])}:{b["line"]}｜{b["head"]}{p}'


def show(bs, full=False, lim=6000):
    s = '\n\n'.join(x['text'] for x in bs)
    if not full and len(s) > lim:
        s = s[:lim] + f'\n…（截断，余下 {len(s) - lim} 字，加 --full 看全，或直接读文件）'
    print(s)


def context(B, i, kind):
    """命中块前后取多少：习题取到下一题；图、式、表取所在三级节，太长就只取前后各两块"""
    head = lambda b: re.search(r'^#{1,3} ', b['text'], re.M)
    same = lambda k: 0 <= k < len(B) and B[k]['file'] == B[i]['file']
    if kind in ('习题', '题', '问题'):
        j = i + 1
        while same(j) and not head(B[j]) and not re.search(r'^\*\*习题 ', B[j]['text'], re.M):
            j += 1
        return i, j
    if kind in ('算法', '代码'):
        j = i + 1
        while same(j) and not head(B[j]) and j < i + 12 and sum(len(b['text']) for b in B[i:j]) < 1200:
            j += 1
        return max(0, i - 1), j
    lo, hi = i, i + 1
    while same(lo - 1) and not head(B[lo]):
        lo -= 1
    while same(hi) and not head(B[hi]):
        hi += 1
    if sum(len(b['text']) for b in B[lo:hi]) > 2500:
        lo, hi = max(lo, i - 2), min(hi, i + 3)
    return lo, hi


def label(bk, kind, num, opt):
    B = load(os.path.join(LIB, BOOK[bk]))
    n = re.escape(num)
    if kind in ('式', '公式'):
        hit = [i for i, b in enumerate(B) if re.search(r'\\tag\{' + n + r'[a-z]?\}', b['text'])]
        if not hit:   # 个别公式没有识别成独立公式，编号留在正文行末
            hit = [i for i, b in enumerate(B) if re.search(r'[（(]' + n + r'[)）]\s*$', b['text'], re.M) and '$' in b['text']]
        ref = r'(?:式|公式)\s*[（(]?\s*' + n + r'(?!\d)'
    elif kind == '图':
        hit = [i for i, b in enumerate(B) if re.search(r'^\*\*图 ' + n + r'\*\*', b['text'], re.M)]
        ref = r'图\s*' + n + r'(?!\d)'
    elif kind in ('表', '算法', '代码'):
        hit = [i for i, b in enumerate(B) if re.search(r'\*\*' + kind + ' ' + n + r'\*\*', b['text'])]
        ref = kind + r'\s*' + n + r'(?!\d)'
    elif kind in ('习题', '题', '问题'):
        hit = [i for i, b in enumerate(B) if re.search(r'^\*\*习题 ' + n + r'\*\*', b['text'], re.M)]
        ref = r'(?:习题|问题)\s*' + n + r'(?!\d)'
    elif kind == '节':
        hs = [i for i, b in enumerate(B) if re.search(r'^#{1,2} ' + n + r'(?:\s|$)', b['text'], re.M)]
        if not hs:
            return False
        i = hs[0]
        lv = 1 if re.search(r'^# ' + n, B[i]['text'], re.M) else 2
        j = i + 1
        while j < len(B) and B[j]['file'] == B[i]['file'] and not (lv == 2 and re.search(r'^## ', B[j]['text'], re.M)):
            j += 1
        print('■', BOOK[bk], where(B[i], bk), f'（到第 {B[j - 1]["end"]} 行）\n')
        show(B[i:j], opt['full'], 9000)
        errata(bk, kind, num)
        return True
    elif kind == '页':
        p = int(num)
        sel = [b for b in B if b['page'] == p or re.search(f'<!--p{p}-->', b['text'])]
        if not sel:
            return False
        print('■', BOOK[bk], where(sel[0], bk), '\n')
        show(sel, opt['full'], 9000)
        errata(bk, kind, num)
        return True
    if not hit:
        return False
    for i in hit[:2]:
        print('■', BOOK[bk], kind, num, '——', where(B[i], bk), '\n')
        lo, hi = context(B, i, kind)
        show(B[lo:hi], opt['full'])
        m = re.search(r'!\[[^\]]*\]\(([^)]+)\)', B[i]['text'])
        if m:
            print('\n图片文件（看不清或要讲图时打开）：', rel(os.path.normpath(os.path.join(os.path.dirname(B[i]['file']), m.group(1)))))
    refs = [b for k, b in enumerate(B) if k not in hit and re.search(ref, b['text'])]
    if refs:
        print('\n正文提到它的地方：')
        for b in refs[:8]:
            m = re.search(ref, b['text'])
            s = re.sub(r'\s+', ' ', b['text'])
            k = re.search(ref, s)
            a = k.start() if k else 0
            print(f'  - {rel(b["file"])}:{b["line"]}（第 {b["page"]} 页）…{s[max(0, a - 50):a + 70]}…')
    errata(bk, kind, num)
    if kind in ('习题', '题', '问题'):
        answer(bk, num, opt)
    return True


def errata(bk, kind, num):
    f = os.path.join(LIB, '勘误.md')
    if not os.path.exists(f):
        return
    n = re.escape(num) + r'(?![\d.]*\d)'
    pat = {'式': r'(?:式|Eq\.?|Equation|[–—、,])\s*[（(]?' + n, '图': r'(?:图|Figure)\s*' + n, '表': r'(?:表|Table)\s*' + n, '算法': r'(?:算法|Algorithm)\s*' + n,
           '习题': r'(?:习题|Exercise|Problem)\s*' + n, '节': r'(?<![\d.])' + re.escape(num) + r'(?:\.\d+)*\s*节'}.get({'公式': '式', '题': '习题', '问题': '习题'}.get(kind, kind))
    if kind == '页':
        pat = f'第 {num} 页】'
    if not pat:
        return
    on, out = False, []
    for ln in open(f, encoding='utf-8'):
        if ln.startswith('## '):
            on = BOOK[bk] in ln
            zh = '中译本' in ln
            new = '未逐条复核' in ln
        loc = re.match(r'^- 【(.*?)】', ln)
        if on and loc and (zh or kind != '页') and re.search(pat, loc.group(1) + '】'):
            src = '英文版官方勘误，中译本未必有' if not zh else '中译本（Gemini 查到，未复核，引用前自己推一遍）' if new else '中译本'
            t = ln[2:].strip()
            out.append(src + '：' + (t[:260] + '…' if len(t) > 260 else t))
    if out:
        print('\n⚠ 勘误：')
        for x in out[:8]:
            print('  -', x)
        if len(out) > 8:
            print(f'  （还有 {len(out) - 8} 条，见 书库/勘误.md）')


def answer(bk, num, opt):
    f = os.path.join(LIB, '解答', BOOK[bk] + '.md')
    if os.path.exists(f):
        m = re.search(r'^## ' + re.escape(num) + r'\n(.*?)(?=^## |\Z)', open(f, encoding='utf-8').read(), re.S | re.M)
        print('\n官方解答（英文，先引导用户自己想，别直接贴）：' + (('\n' + m.group(1).strip()[:3000]) if m else '无'))


def english(bk, kind, num):
    B = load(os.path.join(LIB, '英文', BOOK[bk]))
    n = re.escape(num)
    pat = {'式': r'\\tag\{' + n + r'[a-z]?\}', '公式': r'\\tag\{' + n + r'\}', '图': r'\*\*Figure ' + n + r'\*\*',
           '节': r'^#{1,2} ' + n + r'\s', '习题': r'\*\*习题 ' + n + r'\*\*|^(?:\*\*)?Problem ' + n + r'\b', '表': r'\*\*(?:表|Table) ' + n + r'\*\*'}.get(kind)
    if not pat:
        return
    hit = [i for i, b in enumerate(B) if re.search(pat, b['text'], re.M)]
    print('\n—— 英文版 ——')
    if not hit:
        print('英文版未找到同编号内容')
        return
    i = hit[0]
    print(rel(B[i]['file']) + ':' + str(B[i]['line']))
    show(B[max(0, i - 1):i + 2], False, 2500)


def units():
    """按三级标题切成检索单元（两本书 + 导读讲义）"""
    U = []
    for bk in BOOK:
        cur = None
        for b in load(os.path.join(LIB, BOOK[bk])):
            if cur is None or cur['file'] != b['file'] or re.search(r'^## ', b['text'], re.M):
                cur = dict(bk=bk, file=b['file'], line=b['line'], head=b['head'], page=b['page'], text='', kw='', blocks=[])
                U.append(cur)
            cur['text'] += b['text'] + '\n'
            cur['end'] = b['end']
            cur['blocks'].append(b)
    for f in sorted(glob.glob(os.path.join(ROOT, '统计对照讲义', 'sections', 'L*.tex'))):
        src = open(f, encoding='utf-8').read()
        pos = [m.start() for m in re.finditer(r'\\(?:sub)?section\*?\{', src)] or [0]
        for a, z in zip(pos, pos[1:] + [len(src)]):
            ttl = re.match(r'\\(?:sub)?section\*?\{([^}]*)\}', src[a:])
            blocks, off = [], a
            for p in re.split(r'(\n\s*\n)', src[a:z]):
                if p.strip():
                    blocks.append(dict(text=p, line=src[:off].count('\n') + 1, page=None))
                off += len(p)
            U.append(dict(bk='L', file=f, line=src[:a].count('\n') + 1, end=src[:z].count('\n') + 1, page=None, kw='', blocks=blocks,
                          head='导读 ' + os.path.basename(f)[:-4] + ' ' + (ttl.group(1) if ttl else ''), text=src[a:z]))
    kwf = os.path.join(LIB, '检索词.tsv')
    if os.path.exists(kwf):
        kw = {}
        for ln in open(kwf, encoding='utf-8'):
            p = ln.rstrip('\n').split('\t')
            if len(p) >= 3:
                kw[(p[0], p[1])] = p[2]
        for u in U:
            m = re.match(r'((?:\d+|[A-C])(?:\.\d+)*)', u['head'] or '')
            if m and u['bk'] in BOOK:
                u['kw'] = kw.get((u['bk'], m.group(1)), '')
    return U


FILL = re.compile(r'为什么|为啥|怎么样|怎么|什么|如何|怎样|是不是|能不能|看不懂|没看懂|不懂|请问|一下|意思|到底|需要|要用|可以|的话|这个|那个|[吗呢吧啊呀的]')


# 同一概念的不同叫法（两本书译名不同，或用户的习惯叫法）；搜索时自动互相补上
SYN = [x.split() for x in """
Transformer 变换器
token 词元
dropout 随机丢弃
早停 提前停止
归纳偏置 归纳偏差 归纳偏倚
双下降 双重下降 二次下降
损失函数 误差函数
批量归一化 批归一化 BatchNorm
潜变量 隐变量 潜在变量
过参数化 过度参数化
数据增强 数据增广
logistic 逻辑斯谛 逻辑回归
通用近似 通用逼近 万能近似
得分匹配 分数匹配
黑塞 海森 Hessian
误差曲面 损失曲面 损失面
膨胀卷积 空洞卷积 膨胀率
标准化流 归一化流
偏倚 偏差
因果注意力 掩码自注意力 掩蔽注意力
最大似然 极大似然
维数灾难 维度诅咒
岭回归 权重衰减
重参数化 再参数化
循环网络 循环神经网络 递归神经网络 RNN
卷积网络 卷积神经网络 CNN
图神经网络 GNN
变分自编码器 VAE
对抗网络 GAN
随机梯度下降 SGD
证据下界 ELBO
反卷积 转置卷积
跳跃连接 残差连接 跳层连接
EM算法 期望最大化
""".strip().split('\n')]


def expand(q):
    low = q.lower()
    add = [w for g in SYN if any(x.lower() in low for x in g) for w in g if w.lower() not in low]
    return ' '.join(add)


def grams(q):
    g = []
    q = FILL.sub(' ', q)
    for w in re.findall(r'[A-Za-z][A-Za-z0-9\-]+|[\u4e00-\u9fff]+|\d+(?:\.\d+)*', q):
        if re.match(r'[\u4e00-\u9fff]', w):
            g += [w[i:i + 2] for i in range(len(w) - 1)] if len(w) > 1 else [w]
        else:
            g.append(w.lower())
    return list(dict.fromkeys(g))


def cnt(x, t):
    """词 x 在小写文本 t 里出现几次；英文缩写按整词数（lora 不算 killoran）"""
    if x not in t:
        return 0
    if re.match(r'[a-z]', x):
        return len(re.findall(r'(?<![a-z])' + re.escape(x) + r'(?:s|es)?(?![a-z])', t))
    return t.count(x)


def search(q, opt):
    U = [u for u in units() if not opt['book'] or u['bk'] == opt['book']]
    g = grams(q)
    wt = {x: 1.0 for x in g}
    for x in grams(expand(q)):                            # 同义词权重低一些
        wt.setdefault(x, .35)
    g = list(wt)
    if not g:
        print('没有可搜的词')
        return
    words = [w for w in re.split(r'\s+', FILL.sub(' ', q).strip()) if len(w) > 1]
    low = [u['text'].lower() for u in U]
    df = {x: sum(cnt(x, t) > 0 for t in low) for x in g}
    avg = sum(map(len, low)) / max(1, len(low))
    res = []
    for u, t in zip(U, low):
        s = 0
        for x in g:
            if not df[x] and not cnt(x, u['kw'].lower()):
                continue
            idf = wt[x] * math.log(1 + (len(U) - df[x] + .5) / (df[x] + .5))
            tf = cnt(x, t)
            s += idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * len(t) / avg)) if tf else 0
            s += idf * 1.5 * (cnt(x, (u['head'] or '').lower()) > 0)
            s += idf * 1.0 * (cnt(x, u['kw'].lower()) > 0)
        for w in words:                                   # 整词命中额外加分
            w = w.lower()
            if cnt(w, t):
                s += 1.0
            if cnt(w, u['kw'].lower()) or cnt(w, (u['head'] or '').lower()):
                s += 2.0
        if '习题' in (u['head'] or '') or '问题' == (u['head'] or '')[-2:] or '注释' in (u['head'] or ''):
            s *= .6
        elif '_章引言' in u['file']:
            s *= .8
        if s:
            res.append((s, u))
    res.sort(key=lambda x: -x[0])
    if not res:
        print('未找到：书里没有匹配内容。不要凭记忆编造书中说法，换个词再搜，或直接说明书里没有。')
        return
    none = []
    alltext = ' '.join(low)
    for w in words:
        if cnt(w.lower(), alltext):
            continue
        miss = [x for x in grams(w) if not df.get(x) and not any(cnt(x, u['kw'].lower()) for u in U)]
        if miss and not expand(w):
            none.append(w)
    if none:
        print(f'⚠ 书里没有出现过“{"、".join(none)}”这个说法，下面只是字面相近的地方，可能不相关。不相关就直说书里没讲。')
    both = [x for x in res if x[1]['bk'] != 'L']
    books = both[:opt['n']]
    for bk in BOOK:                                        # 另一本书至少列 2 条，免得被一本占满
        have = [x for x in books if x[1]['bk'] == bk]
        books += [x for x in both if x[1]['bk'] == bk and x not in books and x[0] > .3 * both[0][0]][:max(0, 2 - len(have))]
    guide = [x for x in res if x[1]['bk'] == 'L'][:2]      # 导读讲义最多列 2 条，排在书后面
    for s, u in books + guide:
        bs = [b for b in u['blocks'] if not re.match(r'^(<!--.*?-->\s*)*#{1,3} [^\n]*$', b['text'].strip())] or u['blocks']
        hits = lambda b: sum(wt[x] * (cnt(x, b['text'].lower()) > 0) for x in g if df[x])
        best = max(bs, key=lambda b: hits(b) * 100 - len(b['text']) / 50) if any(map(hits, bs)) else bs[0]
        t = re.sub(r'\s+', ' ', best['text'])
        k = min([t.lower().find(x) for x in g if cnt(x, t.lower())] or [0])
        pb = PM.findall(best['text'][:max(0, min([best['text'].lower().find(x) for x in g if cnt(x, best['text'].lower())] or [0]))])
        pg2 = int(pb[-1]) if pb else best['page']
        tag = {'B': 'Bishop', 'P': 'Prince', 'L': '导读'}[u['bk']]
        pg = f'，第 {u["page"]} 页起' if u['page'] else ''
        print(f'[{tag}] {u["head"]}{pg}  {rel(u["file"])}:{u["line"]}-{u["end"]}（{s:.1f}）\n     L{best["line"]}{f"（第 {pg2} 页）" if pg2 else ""}: …{t[max(0, k - 40):k + 160]}…')


def pageimg(arg):
    m = re.match(r'^([BP]?)\s*(\d+)$', arg.upper())
    bk, p = (m.group(1) or 'B'), int(m.group(2))
    f, off = PDF[bk]
    d = os.path.join(tempfile.gettempdir(), 'dl_pages')
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f'{BOOK[bk]}_p{p}')
    subprocess.run(['pdftoppm', '-png', '-r', '130', '-f', str(p + off), '-l', str(p + off), '-singlefile', os.path.join(ROOT, f), out], check=True)
    print(out + '.png')


def main(a):
    opt = dict(full=False, en=False, n=6, book=None)
    rest = []
    it = iter(a)
    for x in it:
        if x == '--full': opt['full'] = True
        elif x == '--en': opt['en'] = True
        elif x == '-n': opt['n'] = int(next(it))
        elif x == '-b': opt['book'] = next(it).upper()[0]
        else: rest.append(x)
    q = ' '.join(rest).strip()
    if not q or q in ('-h', '--help'):
        print(__doc__)
        return
    if rest[0] in ('原页', '页图'):
        for x in rest[1:]:
            pageimg(x)
        return
    q1 = re.sub(r'^(bishop|毕晓普)\s*', 'B', q, flags=re.I)
    q1 = re.sub(r'^(prince|普林斯|理解深度学习)\s*', 'P', q1, flags=re.I)
    q1 = re.sub(r'\s+', '', q1).replace('（', '(').replace('）', ')')
    m = re.match(r'^([BPbp]?)(图|式|公式|表|节|页|习题|题|问题|算法|代码)\(?((?:\d+|[A-C])(?:[.．]\d+)*)\)?[节页]?$', q1) or \
        (lambda k: k and re.match(r'^([BPbp]?)(页|节)(.+)$', k.group(1) + {'页': '页', '节': '节'}[k.group(3)] + k.group(2)))(re.match(r'^([BPbp]?)第?((?:\d+)(?:\.\d+)*)(页|节)$', q1))
    if m:
        bk = (m.group(1) or opt['book'] or '').upper()
        kind, num = m.group(2), m.group(3).replace('．', '.')
        found = False
        for b in ([bk] if bk else ['B', 'P'] if kind != '页' else ['B']):
            ok = label(b, kind, num, opt)
            if ok and opt['en']:
                english(b, kind, num)
            found |= ok
            if ok and not bk:
                print('\n（没指明哪本书，默认给 Bishop；要 Prince 就加前缀 P）' if b == 'B' else '\n（Bishop 里没有这个编号，以上是 Prince 的）')
                break
        if not found:
            print(f'未找到：{q}。不要凭记忆编造书中内容。可能是编号或书名不对，或识别漏了编号；可以用 `原页 B页码` 看扫描原页。')
            sys.exit(1)
        return
    search(q, opt)


if __name__ == '__main__':
    main(sys.argv[1:])
