import torch, time, os, numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
torch.set_num_threads(1)
NI=19547; IMG='data/img/'; OUT='data/clip/'; os.makedirs(OUT,exist_ok=True)
m=CLIPModel.from_pretrained('openai/clip-vit-base-patch32').eval(); p=CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
t=time.time(); CH=500
for s in range(0,NI,CH):
    if os.path.exists(OUT+'%d.npy'%s): continue
    ids=list(range(s,min(NI,s+CH)))
    while not os.path.exists('img_done') and not all(os.path.exists(IMG+'%d.jpg'%i) for i in ids): time.sleep(5)
    E=np.zeros((len(ids),512),np.float32)
    for b in range(0,len(ids),32):
        ims=[];pos=[]
        for k,i in enumerate(ids[b:b+32]):
            try: ims.append(Image.open(IMG+'%d.jpg'%i).convert('RGB')); pos.append(b+k)
            except Exception: pass
        if ims:
            with torch.no_grad():
                out=m.get_image_features(**p(images=ims,return_tensors='pt'))
                if not torch.is_tensor(out): out=out.pooler_output
            E[pos]=out.numpy()
    np.save(OUT+'%d.npy'%s,E); print('chunk',s,round(time.time()-t),flush=True)
print('ALLDONE',flush=True)
