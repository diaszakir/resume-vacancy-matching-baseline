import json,numpy as np
from transformers import AutoTokenizer
R=json.load(open('rjf.json'))
M={'MiniLM-L6':('sentence-transformers/all-MiniLM-L6-v2',256),'MPNet-base':('sentence-transformers/all-mpnet-base-v2',384),'mMiniLM-L12':('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',128),'LaBSE':('sentence-transformers/LaBSE',256),'mE5-base':('intfloat/multilingual-e5-base',512),'mE5-large':('intfloat/multilingual-e5-large',512),'BGE-M3':('BAAI/bge-m3',512),'CE-MiniLM-msmarco':('cross-encoder/ms-marco-MiniLM-L6-v2',512),'CE-mMiniLM-mmarco':('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1',512)}
out={}
res=R['res']; jds=[R['jds'][q['jd']] for q in R['queries']]
for k,(n,L) in M.items():
    t=AutoTokenizer.from_pretrained(n)
    rl=np.array([len(t(x,add_special_tokens=False)['input_ids']) for x in res]); jl=np.array([len(t(x,add_special_tokens=False)['input_ids']) for x in jds])
    if k.startswith('CE'):
        cov=np.mean([min(1,max(0,(L-3-min(j,L//2))/r)) for j in jl for r in rl[:50]])  # approx
    else: cov=np.mean(np.minimum(1,(L-2)/rl))
    out[k]=dict(maxlen=L,res_tokens=float(rl.mean()),jd_tokens=float(jl.mean()),res_cov=float(np.mean(np.minimum(1,(L-2)/rl))),jd_cov=float(np.mean(np.minimum(1,(L-2)/jl))),frac_res_truncated=float(np.mean(rl>L-2)))
    print(k,{a:round(b,3) for a,b in out[k].items()})
json.dump(out,open('results/coverage.json','w'),indent=1)
