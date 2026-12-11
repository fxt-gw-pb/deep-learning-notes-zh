import re,glob,sys,collections,json
root,name=sys.argv[1:3]
tags=collections.defaultdict(list); figs=collections.defaultdict(list); ex=collections.defaultdict(list)
for f in glob.glob(f'{root}/{name}/**/*.md',recursive=True):
    s=open(f).read()
    for m in re.finditer(r'\\tag\{([0-9A-C]+)\.(\d+)[a-z]?\}',s): tags[m.group(1)].append(int(m.group(2)))
    for m in re.finditer(r'^\*\*图 ([0-9A-C]+)\.(\d+)\*\*',s,re.M): figs[m.group(1)].append(int(m.group(2)))
    for m in re.finditer(r'^\*\*习题 ([0-9A-C]+)\.(\d+)\*\*',s,re.M): ex[m.group(1)].append(int(m.group(2)))
    if s.count('$$')%2: print('奇数$$',f)
k=lambda c:(0,int(c)) if c.isdigit() else (1,c)
for nm,D in (('式',tags),('图',figs),('习题',ex)):
    tot=0;out=[]
    for c in sorted(D,key=k):
        v=D[c]; tot+=len(set(v)); miss=sorted(set(range(1,max(v)+1))-set(v)); dup=[x for x,n in collections.Counter(v).items() if n>1]
        if miss or dup: out.append(f'{c}章 缺{miss} 重{dup}')
    print(nm,'共',tot,'；','; '.join(out))
