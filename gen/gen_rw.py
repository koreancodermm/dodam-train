# 5차 신경망으로 처음 보는 백과 글을 여러 번 풀어 쓰고, 시험 조건 5가지를 모두 통과한 답만 남긴다.
# python3 gen_rw.py 모델.pkl wins.json 조각번호 조각수 출력.json
import sys,os
MP,WF,SH,NS,OUT=sys.argv[1:6];sys.argv=[sys.argv[0],MP,'1']
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'head.py'),encoding='utf8').read())
import json,re
def copied(g,w,L=20):
    G=re.sub(r'\s','',g);W=re.sub(r'\s','',w);return any(G[i:i+L] in W for i in range(0,max(1,len(G)-L+1)))
W=json.load(open(WF));W=W[int(SH)::int(NS)]
keep=[];K=int(os.environ.get('GK','3'))
for b in range(0,len(W),64):
    it=W[b:b+64];best={}
    for k in range(K):
        G=gen([enc('#'+w,q) for w,q in it],temp=.6,seed=100*b+k)
        for j,(g,(w,q)) in enumerate(zip(G,it)):
            if j in best:continue
            if faithful(g,w,q) and not repeat(g) and ends(g) and len(g)>=len(w)*.45 and not copied(g,w):best[j]=g
    keep+=[['#'+it[j][0],it[j][1],g] for j,g in best.items()]
    json.dump(keep,open(OUT,'w'),ensure_ascii=False);print(b+len(it),'/',len(W),'kept',len(keep),flush=True)
