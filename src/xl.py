import json,numpy as np
R=json.load(open('rjf.json'))
exec(open('src/evaluate.py').read().split('gold=(A1+A2)')[0])
rng=np.random.default_rng(0)
out={}
for m in ['BM25','TF-IDF','MiniLM-L6','MPNet-base','mMiniLM-L12','LaBSE','mE5-base','mE5-large','BGE-M3','CE-MiniLM-msmarco','CE-mMiniLM-mmarco']:
    e=np.array(per_query_rjf(json.load(open(f'results/scores/rjf_en350__{m}.json'))['scores'])['nDCG@10'])
    r=np.array(per_query_rjf(json.load(open(f'results/scores/rjf_ru__{m}.json'))['scores'])['nDCG@10'])
    d=r-e; flips=rng.choice([-1,1],(10000,len(d))); p=(np.abs((flips*d).mean(1))>=abs(d.mean())-1e-12).mean()
    out[m]=dict(en=e.mean(),ru=r.mean(),delta=d.mean(),ret=r.mean()/e.mean(),p=p)
    print(f"{m:20s} EN {e.mean():.3f} RU {r.mean():.3f} d {d.mean():+.3f} ({100*(r.mean()/e.mean()-1):+.1f}%) p={p:.4f}")
json.dump(out,open('results/xl.json','w'),indent=1)
