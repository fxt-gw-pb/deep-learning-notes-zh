import glob,os,re,json,sys,shutil,difflib
R=os.path.expanduser('~/.cache/agy-collab/runs/'); L='/Users/fpb/Obsidian_Vault/self-learning/DeepLearning/'
SINCE='1207_09'   # 只收这个时间（MMDD_HH）之后的 run；之前的已收过
def runs(pat): return sorted(d for d in glob.glob(R+'*_work_dl_*') if (os.path.basename(d)[:7]>=SINCE or os.path.exists(d+'/work/fixes_2.jsonl') or os.path.exists(d+'/work/book_errors_2.txt')) and re.search(r'_dl_('+pat+')$',d))
def nav():
    n=0; kw={}
    for d in runs(r'N[BP]\d'):
        for f in glob.glob(d+'/work/*.md'):
            m=re.match(r'(Bishop|Prince)_(第\d+章|附录[A-C])',os.path.basename(f))
            if not m: print('?',f); continue
            t=glob.glob(L+f'书库/{m.group(1)}/{m.group(2)}_*')
            if not t:
                z=re.sub(r'\d+',lambda q:f'{int(q.group()):02d}',m.group(2)); t=glob.glob(L+f'书库/{m.group(1)}/{z}_*')
            if t: shutil.copy(f,t[0]+'/00_导航.md'); n+=1
            else: print('无目录',f)
        k=d+'/work/kw.tsv'
        if os.path.exists(k):
            for ln in open(k):
                p=ln.rstrip('\n').split('\t')
                if len(p)>=3: kw[(p[0],p[1].strip())]=p[2]
    with open(L+'书库/检索词.tsv','w') as f:
        for (b,s),w in sorted(kw.items(),key=lambda x:(x[0][0],[int(y) if y.isdigit() else 100+ord(y[0]) for y in x[0][1].split('.')])): f.write(f'{b}\t{s}\t{w}\n')
    print('导航',n,'检索词',len(kw))
def fixes(pat,apply):
    log=L+'书库/_维护/校对记录.jsonl'; done=set()
    if os.path.exists(log): done={json.loads(x)['id'] for x in open(log)}
    st={'ok':0,'dup':0,'miss':0,'skip':0}; bad=[]
    for d in runs(pat):
        k=re.search(r'_dl_(\w+)$',d).group(1)
        f=d+'/work/fixes.jsonl' if os.path.basename(d)[:7]>=SINCE else d+'/work/fixes_2.jsonl'   # 早先的 run 续跑时另存 fixes_2
        if not os.path.exists(f): continue
        for i,ln in enumerate(open(f)):
            if not ln.strip(): continue
            id_=f'{os.path.basename(d)}:{os.path.basename(f)}:{i}'
            if id_ in done: st['skip']+=1; continue
            x=json.loads(ln); p=x['file']; p=p.split('DeepLearning/')[-1]; fp=L+p
            if not os.path.exists(fp): bad.append((id_,'无文件',p)); st['miss']+=1; continue
            s=open(fp).read(); c=s.count(x['old'])
            if c!=1: bad.append((id_,f'出现{c}次',p[-30:],x['old'][:60],x['new'][:60])); st['miss' if c==0 else 'dup']+=1; continue
            if x['old']==x['new']: continue
            if apply:
                open(fp,'w').write(s.replace(x['old'],x['new']))
                open(log,'a').write(json.dumps(dict(id=id_,**x),ensure_ascii=False)+'\n')
            st['ok']+=1
    print(st)
    for b in bad: print('  ✗',b)
def errata(apply):
    """各 run 的 book_errors*.txt 并进 书库/勘误.md 第四（Bishop）、五（Prince）部分，按页码排，去重。"""
    p=L+'书库/勘误.md'; s=open(p).read(); n={}; odd=[]
    loc=lambda l: re.match(r'- 【(.*?)】',l).group(1)
    def key(l):
        m=re.search(r'第 ?(\d+)(?:[–、\-]\d+)? ?页',loc(l)); return int(m.group(1)) if m else 9999
    parts=re.split(r'(?m)^(?=## )',s)
    known={loc(l) for q in parts if q.startswith('## 三') for l in q.split('\n') if l.startswith('- 【')}
    for b,name,head in (('B','Bishop','## 四'),('P','Prince','## 五')):
        j=next(i for i,q in enumerate(parts) if q.startswith(head)); t,*_=parts[j].split('\n')
        old=[l for l in parts[j].split('\n') if l.startswith('- 【')]; new=[]
        for d in runs(r'P'+b+r'\d+'):
            fs=glob.glob(d+'/work/book_errors*.txt') if os.path.basename(d)[:7]>=SINCE else glob.glob(d+'/work/book_errors_2.txt')
            for f in fs:
                for l in open(f):
                    l=l.strip()
                    if not l: continue
                    if not re.match(r'- 【.*?】',l): odd.append((os.path.basename(d),l[:80])); continue
                    if l in old or l in new or (b=='B' and loc(l) in known): continue
                    new.append(l)
        parts[j]=t+'\n\n'+'\n'.join(sorted(old+new,key=key))+'\n\n'; n[name]=len(new)
    if apply: open(p,'w').write(''.join(parts).rstrip()+'\n')
    print('勘误新增',n)
    for o in odd: print('  格式不对，没收：',*o)
if __name__=='__main__':
    if sys.argv[1]=='nav': nav()
    elif sys.argv[1]=='errata': errata(sys.argv[2:]==['apply'])
    else: fixes(sys.argv[2],sys.argv[1]=='apply')
