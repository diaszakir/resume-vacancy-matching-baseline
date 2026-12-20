import json,numpy as np
exec(open('src/evaluate.py').read().split('gold=(A1+A2)')[0])
rng=np.random.default_rng(7)
def nd(t,m): return np.array(per_query_rjf(json.load(open(f'results/scores/{t}__{m}.json'))['scores'])['nDCG@10'])
def ptest(a,b):
    d=a-b; flips=rng.choice([-1,1],(20000,len(d))); return d.mean(), (np.abs((flips*d).mean(1))>=abs(d.mean())-1e-12).mean()
out={}
for t in ['rjf_ru','rjf_en350','rjf_en']:
    for a,b in [('mE5-large','MPNet-base'),('mE5-large','BM25'),('BGE-M3','MPNet-base'),('mE5-large','LaBSE')]:
        d,p=ptest(nd(t,a),nd(t,b)); out[f'{t}:{a}-{b}']=(d,p); print(t,a,'vs',b,f'{d:+.3f} p={p:.4f}')
json.dump(out,open('results/extra_tests.json','w'),indent=1)
