# item_meta.jsonl -> meta.pkl (모델에 쓰는 컬럼만 추림)
import json, pandas as pd, numpy as np
rows=[]
with open('data/item_meta.jsonl') as f:
    for line in f:
        d=json.loads(line); det=d.get('details') or {}
        rows.append(dict(item_id=d['item_id'], title=d.get('title') or '', store=d.get('store') or '', cats=d.get('categories') or [],
                         price=d.get('price'), avg=d.get('average_rating'), nrat=d.get('rating_number'),
                         dfa=det.get('Date First Available'), dept=det.get('Department'), main=d.get('main_category')))
m=pd.DataFrame(rows).sort_values('item_id').reset_index(drop=True)
assert (m.item_id.values==np.arange(len(m))).all()
m.to_pickle('meta.pkl'); print('saved meta.pkl', len(m))
