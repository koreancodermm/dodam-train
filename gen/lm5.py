import jax,jax.numpy as jnp,numpy as np,optax,json,random,time,sys,pickle
V0=json.load(open('/tmp/gv3.json'));SP=['<p>','<s>','<u>','<a>','</a>','<unk>'];V=SP+V0;ID={c:i for i,c in enumerate(V)};NV=len(V)
D,L,H,FF,T=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[5]),int(sys.argv[2])*3,192
def enc(c,u,a,T=T):
    e=lambda s:[ID.get(x,5) for x in s]
    x=[1]+e(c[-125:] if c.startswith('#') else c[-40:])+[2]+e(u)+[3];y=e(a)+[4];s=(x+y)[:T];m=[0]*(len(x)-1)+[1]*len(y);m=m[:T-1]
    return s+[0]*(T-len(s)),m+[0]*(T-1-len(m))
def init(k):
    ks=iter(jax.random.split(k,64));n=lambda *s,sc=.02:jax.random.normal(next(ks),s)*sc
    P={'E':n(NV,D),'pos':n(T,D),'lf':jnp.ones(D)}
    for i in range(L):P[f'{i}']={'ln1':jnp.ones(D),'ln2':jnp.ones(D),'qkv':n(D,3*D),'o':n(D,D,sc=.02/np.sqrt(2*L)),'f1':n(D,FF),'f2':n(FF,D,sc=.02/np.sqrt(2*L))}
    return P
def rms(x,g):return x*jax.lax.rsqrt((x*x).mean(-1,keepdims=True)+1e-5)*g
def fwd(P,x):
    B,t=x.shape;h=P['E'][x]+P['pos'][:t];msk=jnp.tril(jnp.ones((t,t),bool))
    for i in range(L):
        p=P[f'{i}'];q,k,v=jnp.split(rms(h,p['ln1'])@p['qkv'],3,-1);sh=lambda z:z.reshape(B,t,H,D//H).transpose(0,2,1,3)
        a=jnp.where(msk,(sh(q)@sh(k).transpose(0,1,3,2))/np.sqrt(D//H),-1e9);a=jax.nn.softmax(a,-1)@sh(v)
        h=h+a.transpose(0,2,1,3).reshape(B,t,D)@p['o'];h=h+jax.nn.gelu(rms(h,p['ln2'])@p['f1'])@p['f2']
    return rms(h,P['lf'])@P['E'].T
def loss(P,x,m):
    lg=fwd(P,x[:,:-1]);l=optax.softmax_cross_entropy_with_integer_labels(lg,x[:,1:]);return (l*m).sum()/m.sum()
if __name__=='__main__':
    DT=json.load(open('/tmp/gd5.json'));random.seed(1);random.shuffle(DT);hold=DT[:2000];DT=DT[2000:]
    STEPS=int(sys.argv[1]);BS=64
    P=init(jax.random.PRNGKey(0));import pickle as _pk;P=jax.tree.map(jnp.array,_pk.load(open('/home/claude/song/gen2/lm4_final.pkl','rb')));sch=optax.warmup_cosine_decay_schedule(1e-5,5e-4,min(300,STEPS//4),STEPS,5e-5)
    opt=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(sch,b2=.98,weight_decay=.05));S=opt.init(P)
    @jax.jit
    def step(P,S,x,m):
        l,g=jax.value_and_grad(loss)(P,x,m);u,S=opt.update(g,S,P);return optax.apply_updates(P,u),S,l
    ev=jax.jit(loss)
    BK=[48,96,144,192];ln=lambda x:min((len(x[0][-125:]) if x[0].startswith('#') else len(x[0][-40:]))+len(x[1])+len(x[2])+4,192);G={b:[] for b in BK}
    for x in DT:G[next(b for b in BK if ln(x)<=b)].append(x)
    print({b:len(v) for b,v in G.items()},flush=True);W=np.array([len(G[b])*b for b in BK],float);W/=W.sum();W=np.array([len(G[b]) for b in BK],float);W/=W.sum();pos={b:0 for b in BK}
    def bt(src=None,i=0):
        if src is not None:
            b=[enc(*x,T=192) for x in src[:BS*2]];return jnp.array([x for x,_ in b]),jnp.array([m for _,m in b],jnp.float32)
        k=BK[np.random.choice(4,p=W)];g=G[k];o=pos[k];pos[k]=(o+BS)%max(1,len(g)-BS);b=[enc(*x,T=k) for x in g[o:o+BS]]
        return jnp.array([x for x,_ in b]),jnp.array([m for _,m in b],jnp.float32)
    hx,hm=bt(hold);t0=time.time();la=0
    for i in range(STEPS):
        x,m=bt();P,S,l=step(P,S,x,m);la=.98*la+.02*float(l) if i else float(l)
        if i%500==0 or i==STEPS-1:print(i,round(la,3),round(float(ev(P,hx,hm)),3),round(time.time()-t0),flush=True)
        if i%500==499 or i==STEPS-1:pickle.dump(jax.tree.map(np.array,P),open(sys.argv[4],'wb'))
