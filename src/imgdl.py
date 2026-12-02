import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
OUT='data/img/'; os.makedirs(OUT,exist_ok=True)
N=int(sys.argv[1]) if len(sys.argv)>1 else 10**9
urls={}
with open('data/item_meta.jsonl') as f:
    for line in f:
        d=json.loads(line); im=d.get('images') or []
        if not im: continue
        main=[x for x in im if x.get('variant')=='MAIN'] or im
        u=main[0].get('large') or main[0].get('hi_res') or main[0].get('thumb')
        if u: urls[d['item_id']]=u
print('items with url',len(urls),list(urls.items())[:2],flush=True)
def get(kv):
    i,u=kv; p=OUT+'%d.jpg'%i
    if os.path.exists(p) and os.path.getsize(p)>500: return 1
    for _ in range(3):
        try:
            req=urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'})
            data=urllib.request.urlopen(req,timeout=15).read()
            if len(data)>500:
                open(p,'wb').write(data); return 1
        except Exception as e: err=e; time.sleep(0.5)
    return 0
t=time.time(); todo=sorted(urls.items())[:N]
with ThreadPoolExecutor(64) as ex: res=list(ex.map(get,todo))
print("ok",sum(res),"of",len(todo),"sec",round(time.time()-t),flush=True); open("img_done","w").write("1")
