import numpy as np, scipy.stats as st, re
txt=open('data/vanetik/annotations-for-the-first-30-vacancies.txt').read()
def grab(name):
    s=txt.split(name)[1].split(']]')[0]+']]'
    s=re.sub(r'#[^\n]*','',s.split('=',1)[1])
    return np.array(eval(s))
A1,A2=grab('ANNOTATOR_1_RANKINGS'),grab('ANNOTATOR_2_RANKINGS')
np.save('A1.npy',A1);np.save('A2.npy',A2)
print(A1.shape,A2.shape)
rho=[st.spearmanr(a,b).statistic for a,b in zip(A1,A2)]
print('IAA spearman mean',np.nanmean(rho), 'median',np.median(rho))
print('top1 agree', np.mean([np.argmin(a)==np.argmin(b) for a,b in zip(A1,A2)]))
print('A1 dup rows',[i+1 for i,a in enumerate(A1) if len(set(a))<5],[i+1 for i,a in enumerate(A2) if len(set(a))<5])
# alternative interpretation: arrays as ordered lists -> convert to ranks
def inv(a):
    r=np.zeros(5);
    for pos,v in enumerate(a): r[v-1]=pos+1
    return r
rho2=[st.spearmanr(inv(a),inv(b)).statistic for a,b in zip(A1,A2) if len(set(a))==5]
print('alt interp IAA',np.mean(rho2))
print('A1 mean rank per vac',A1.mean(0),'A2',A2.mean(0))
