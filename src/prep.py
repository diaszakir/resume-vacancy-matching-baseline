import json, pandas as pd
from datasets import load_dataset
d=load_dataset('cnamuangtoun/resume-job-description-fit')
t=d['test'].to_pandas(); tr=d['train'].to_pandas()
print('JD overlap train/test', len(set(t.job_description_text)&set(tr.job_description_text)), 'resume overlap', len(set(t.resume_text)&set(tr.resume_text)))
t=t.drop_duplicates(['resume_text','job_description_text'])
jds=sorted(t.job_description_text.unique()); res=sorted(t.resume_text.unique())
grade={'No Fit':0,'Potential Fit':1,'Good Fit':2}
q=[]
for j,g in t.groupby('job_description_text'):
    if len(g)>=5 and g.label.nunique()>1:
        q.append({'jd':jds.index(j),'cands':[res.index(r) for r in g.resume_text],'rel':[grade[l] for l in g.label]})
json.dump({'jds':jds,'res':res,'queries':q},open('rjf.json','w'))
import numpy as np
print('queries',len(q),'pairs',sum(len(x['cands']) for x in q),'cands/query',np.mean([len(x['cands']) for x in q]),np.median([len(x['cands']) for x in q]))
print('JD words',np.mean([len(x.split()) for x in jds]),'res words',np.mean([len(x.split()) for x in res]))
lab=np.concatenate([x['rel'] for x in q]); print(np.bincount(lab))
