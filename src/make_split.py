# train.csv 에서 유저별 20%를 무작위로 떼어 검증용 정답으로 사용 (seed 0) -> trn.pkl, val.pkl
from common import *
tr=load(); a,b=split(tr, frac=0.2, seed=0)
a.to_pickle('trn.pkl'); b.to_pickle('val.pkl'); print('fit', len(a), 'holdout', len(b))
