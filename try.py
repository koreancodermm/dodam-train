# 도담 시험기: python3 try.py 대화파일.txt  (한 줄에 메시지 하나, 한 파일은 이어지는 한 대화)
import sys, gzip, os
from playwright.sync_api import sync_playwright as P
here=os.path.dirname(os.path.abspath(__file__)); page=os.path.join(here,'dodam.html')
if not os.path.exists(page): open(page,'wb').write(gzip.open(page+'.gz').read())
with P() as p:
    try: b=p.chromium.launch()
    except Exception: b=p.chromium.launch(executable_path='/usr/bin/google-chrome')
    g=b.new_page(viewport={'width':760,'height':720}); g.on('pageerror',lambda e:print('ERR',e))
    g.route('http*://**/*',lambda r:r.abort())   # 인터넷은 막고 도담 혼자 대답하게 한다
    g.goto('file://'+page); g.wait_for_timeout(4000)
    for a in open(sys.argv[1],encoding='utf8').read().strip().split('\n'):
        m=g.evaluate("document.querySelectorAll('.b').length"); g.fill('#say',a); g.press('#say','Enter')
        try:
            g.wait_for_function("m=>{const b=[...document.querySelectorAll('.b')];return b.length>m+1&&!/찾는 중|찾아볼게\\.\\.\\.|비교하는/.test(b.at(-1).innerText)}",arg=m,timeout=30000); g.wait_for_timeout(450)
            g.wait_for_function("!/think|read/.test(document.querySelector('#dd').className.baseVal)",timeout=30000); g.wait_for_timeout(250)
        except Exception: print(a,'→ (대답 없음: 시간 초과)'); continue
        print(a,'→',g.evaluate("m=>[...document.querySelectorAll('.b')].slice(m+1).map(e=>e.innerText).join(' // ')",m).replace('\n',' / ')[:400],flush=True)
