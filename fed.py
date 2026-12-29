# 도담 나눠서 학습하기 (로컬 SGD / DiLoCo 방식)
# 여러 대화(컴퓨터)가 같은 신경망을 각자 다른 자료로 조금씩 학습하고,
# GitHub 릴리스를 게시판처럼 써서 신경망을 주고받아 평균을 낸다.
#   대장:  python3 fed.py boss   --repo OWNER/NAME --workers 2 --rounds 12
#   일꾼:  python3 fed.py worker --repo OWNER/NAME --id 0 --steps 500
#   시작:  python3 fed.py setup  --repo OWNER/NAME --init lm.pkl --data gd.json --vocab gv.json
import argparse,os,sys,json,time,random,subprocess,pickle,gzip,io,hashlib
import numpy as np
TAG='dodam-train';WD=os.path.expanduser('~/fedwork');os.makedirs(WD,exist_ok=True)
def sh(*a,check=True):
    r=subprocess.run(a,capture_output=True,text=True)
    if check and r.returncode:raise RuntimeError(' '.join(a)+'\n'+r.stderr[-800:])
    return r.stdout
def assets(repo):
    try:return {x['name'] for x in json.loads(sh('gh','release','view',TAG,'-R',repo,'--json','assets'))['assets']}
    except Exception:return set()
def up(repo,path,name=None):
    p=path
    if name and os.path.basename(path)!=name:p=os.path.join(WD,name);os.replace(path,p) if os.path.dirname(path)==WD else open(p,'wb').write(open(path,'rb').read())
    for k in range(5):
        try:sh('gh','release','upload',TAG,p,'-R',repo,'--clobber');return
        except Exception as e:print('업로드 다시',k,e,flush=True);time.sleep(20)
    raise SystemExit('업로드 실패')
def down(repo,name):
    for k in range(5):
        try:sh('gh','release','download',TAG,'-R',repo,'-p',name,'-D',WD,'--clobber');return os.path.join(WD,name)
        except Exception as e:print('내려받기 다시',k,e,flush=True);time.sleep(20)
    raise SystemExit('내려받기 실패')
def wait(repo,names,every=int(os.environ.get("FEDWAIT","30")),limit=3*3600):
    t=time.time()
    while True:
        a=assets(repo)
        if 'STOP' in a:return None
        if all(n in a for n in names):return True
        if time.time()-t>limit:return False
        time.sleep(every)
# 신경망 저장: float16 + gzip (용량 줄이기)
def flat(P,pre=''):
    o={}
    for k,v in P.items():
        if isinstance(v,dict):o.update(flat(v,pre+k+'/'))
        else:o[pre+k]=np.asarray(v)
    return o
def unflat(o):
    P={}
    for k,v in o.items():
        d=P;ks=k.split('/')
        for x in ks[:-1]:d=d.setdefault(x,{})
        d[ks[-1]]=v
    return P
def save(P,path):
    b=io.BytesIO();np.savez(b,**{k:v.astype(np.float16) for k,v in flat(P).items()});open(path,'wb').write(gzip.compress(b.getvalue(),3))
def load(path):
    z=np.load(io.BytesIO(gzip.decompress(open(path,'rb').read())));return unflat({k:z[k].astype(np.float32) for k in z.files})
def setup(a):
    try:sh('gh','release','view',TAG,'-R',a.repo)
    except Exception:sh('gh','release','create',TAG,'-R',a.repo,'-t','도담 학습 게시판','-n','신경망을 주고받는 곳. 지우지 마세요.','--prerelease')
    P=pickle.load(open(a.init,'rb'));save(P,os.path.join(WD,'global_r0.npz.gz'));up(a.repo,os.path.join(WD,'global_r0.npz.gz'))
    raw=open(a.data,'rb').read();open(os.path.join(WD,'data.json.gz'),'wb').write(gzip.compress(raw,6));up(a.repo,os.path.join(WD,'data.json.gz'))
    open(os.path.join(WD,'vocab.json'),'wb').write(open(a.vocab,'rb').read());up(a.repo,os.path.join(WD,'vocab.json'))
    cfg={'D':a.D,'L':a.L,'H':a.H,'T':192,'lr':a.lr,'workers':a.workers,'rounds':a.rounds,'steps':a.steps,'bs':64}
    open(os.path.join(WD,'config.json'),'w').write(json.dumps(cfg));up(a.repo,os.path.join(WD,'config.json'));print('준비 끝',cfg)
def boss(a):
    cfg=json.load(open(down(a.repo,'config.json')));W=cfg['workers'];mom=None;G=load(down(a.repo,'global_r0.npz.gz'))
    for r in range(cfg['rounds']):
        names=[f'w{i}_r{r}.npz.gz' for i in range(W)]
        ok=wait(a.repo,names)
        if ok is None:print('멈춤 신호');return
        have=[n for n in names if n in assets(a.repo)]
        if not have:print('일꾼이 아무도 안 와서 끝');return
        Ws=[flat(load(down(a.repo,n))) for n in have];g=flat(G)
        # 바깥 단계: 일꾼들이 움직인 방향의 평균으로, 모멘텀을 조금 넣어 옮긴다 (DiLoCo)
        delta={k:np.mean([w[k] for w in Ws],0)-g[k] for k in g}
        mom={k:(0.6*mom[k] if mom else 0)+delta[k] for k in g};new={k:g[k]+delta[k]+0.6*mom[k] if r>0 else g[k]+delta[k] for k in g}
        G=unflat(new);p=os.path.join(WD,f'global_r{r+1}.npz.gz');save(G,p);up(a.repo,p)
        pickle.dump(G,open(os.path.join(WD,'global_latest.pkl'),'wb'));print(f'{r+1}번째 합치기 끝 (일꾼 {len(have)}/{W})',time.strftime('%H:%M'),flush=True)
    up(a.repo,os.path.join(WD,'config.json'),'DONE');print('모두 끝')
def worker(a):
    import jax,jax.numpy as jnp,optax
    cfg=json.load(open(down(a.repo,'config.json')));V=['<p>','<s>','<u>','<a>','</a>','<unk>']+json.load(open(down(a.repo,'vocab.json')));ID={c:i for i,c in enumerate(V)}
    D,L,H,T=cfg['D'],cfg['L'],cfg['H'],cfg['T'];W=cfg['workers'];BS=cfg['bs'];steps=a.steps or cfg['steps']
    DT=json.loads(gzip.decompress(open(down(a.repo,'data.json.gz'),'rb').read()));random.seed(100+a.id);DT=DT[a.id::W];random.shuffle(DT)
    def enc(c,u,x,T):
        e=lambda s:[ID.get(ch,5) for ch in s];p=[1]+e(c[-125:] if c.startswith('#') else c[-40:])+[2]+e(u)+[3];y=e(x)+[4];s=(p+y)[:T];m=([0]*(len(p)-1)+[1]*len(y))[:T-1]
        return s+[0]*(T-len(s)),m+[0]*(T-1-len(m))
    BK=[48,96,144,192];ln=lambda x:min((len(x[0][-125:]) if x[0].startswith('#') else len(x[0][-40:]))+len(x[1])+len(x[2])+4,192);G={b:[] for b in BK}
    for x in DT:G[next(b for b in BK if ln(x)<=b)].append(x)
    Wt=np.array([len(G[b]) for b in BK],float);Wt/=Wt.sum();pos={b:0 for b in BK}
    def bt():
        k=BK[np.random.choice(4,p=Wt)];g=G[k];o=pos[k];pos[k]=(o+BS)%max(1,len(g)-BS);b=[enc(*x,T=k) for x in g[o:o+BS]]
        return jnp.array([x for x,_ in b]),jnp.array([m for _,m in b],jnp.float32)
    def rms(x,g):return x*jax.lax.rsqrt((x*x).mean(-1,keepdims=True)+1e-5)*g
    def fwd(P,x):
        B,t=x.shape;h=P['E'][x]+P['pos'][:t];msk=jnp.tril(jnp.ones((t,t),bool))
        for i in range(L):
            p=P[f'{i}'];q,k,v=jnp.split(rms(h,p['ln1'])@p['qkv'],3,-1);s=lambda z:z.reshape(B,t,H,D//H).transpose(0,2,1,3)
            at=jnp.where(msk,(s(q)@s(k).transpose(0,1,3,2))/np.sqrt(D//H),-1e9);at=jax.nn.softmax(at,-1)@s(v)
            h=h+at.transpose(0,2,1,3).reshape(B,t,D)@p['o'];h=h+jax.nn.gelu(rms(h,p['ln2'])@p['f1'])@p['f2']
        return rms(h,P['lf'])@P['E'].T
    def loss(P,x,m):l=optax.softmax_cross_entropy_with_integer_labels(fwd(P,x[:,:-1]),x[:,1:]);return (l*m).sum()/m.sum()
    total=steps*cfg['rounds'];sch=optax.warmup_cosine_decay_schedule(cfg['lr']*.05,cfg['lr'],min(200,total//10),total,cfg['lr']*.05)
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(sch,b2=.98,weight_decay=.05));S=None
    @jax.jit
    def step(P,S,x,m):
        l,g=jax.value_and_grad(loss)(P,x,m);u,S=opt.update(g,S,P);return optax.apply_updates(P,u),S,l
    for r in range(cfg['rounds']):
        n=f'global_r{r}.npz.gz';ok=wait(a.repo,[n])
        if not ok:print('멈춤' if ok is None else '대장이 안 와서 끝');return
        P=jax.tree.map(jnp.array,load(down(a.repo,n)))
        if S is None:S=opt.init(P)
        t0=time.time();la=0
        for i in range(steps):
            x,m=bt();P,S,l=step(P,S,x,m);la=.98*la+.02*float(l) if i else float(l)
        p=os.path.join(WD,f'w{a.id}_r{r}.npz.gz');save(jax.tree.map(np.array,P),p);up(a.repo,p)
        print(f'일꾼 {a.id}: {r}번째 학습 끝, 오차 {la:.3f}, {time.time()-t0:.0f}초',time.strftime('%H:%M'),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--repo',required=True);ap.add_argument('--id',type=int,default=0);ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--rounds',type=int,default=12);ap.add_argument('--steps',type=int,default=500);ap.add_argument('--init');ap.add_argument('--data');ap.add_argument('--vocab')
    ap.add_argument('--D',type=int,default=384);ap.add_argument('--L',type=int,default=7);ap.add_argument('--H',type=int,default=6);ap.add_argument('--lr',type=float,default=4e-4)
    a=ap.parse_args();{'setup':setup,'boss':boss,'worker':worker}[a.mode](a)
