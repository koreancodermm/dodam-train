# Actions 조각 하나: 신경망을 받아 풀어 쓰기를 짓고, 통과한 답을 올린다.
import sys,os,pickle,subprocess,shutil,importlib.util
repo,model,sh,ns=sys.argv[1:5]
sys.argv=['fed.py'];spec=importlib.util.spec_from_file_location('fed',os.path.join(os.path.dirname(__file__),'..','fed.py'));f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
f.WD='/tmp/gw';os.makedirs(f.WD,exist_ok=True)
M=f.load(f.down(repo,model));pickle.dump(M,open('/tmp/gw/m.pkl','wb'))
shutil.copy(os.path.join(os.path.dirname(__file__),'gv3.json'),'/tmp/gv3.json')
out=f'/tmp/gw/selfrw-{sh}.json';env=dict(os.environ,EVL='14',EVNR='4',GRD=os.path.dirname(os.path.abspath(__file__)))
p=subprocess.Popen([sys.executable,os.path.join(os.path.dirname(__file__),'gen_rw.py'),'/tmp/gw/m.pkl',os.path.join(os.path.dirname(__file__),'wins.json'),sh,ns,out],env=env)
import time;t=time.time()
while p.poll() is None:
    time.sleep(600)
    if os.path.exists(out):f.up(repo,out)   # 10분마다 중간 결과를 올린다
    if time.time()-t>5.3*3600:p.kill();break
if os.path.exists(out):f.up(repo,out)
