import json,numpy as np,scipy.stats as st,glob,os
A1,A2=np.load('A1.npy'),np.load('A2.npy'); G=(A1+A2)/2
print('mean gold rank per vacancy',G.mean(0).round(2),'A1',A1.mean(0).round(2),'A2',A2.mean(0).round(2))
# LOO vacancy prior
rho=[]
for i in range(30):
    prior=np.delete(G,i,0).mean(0); rho.append(st.spearmanr(prior,G[i]).statistic)
print('LOO prior spearman',np.mean(rho))
for a,n in [(A1,'A1'),(A2,'A2')]:
    r=[st.spearmanr(np.delete(a,i,0).mean(0),a[i]).statistic for i in range(30)]; print(n,'self-prior',np.nanmean(r))
# Friedman test: do vacancies differ systematically?
print('Friedman G',st.friedmanchisquare(*G.T)); print('Friedman A1',st.friedmanchisquare(*A1.T),'A2',st.friedmanchisquare(*A2.T))
V=json.load(open('data.json')); print([ (v['job_title'],len(v['job_description'].split())) for v in V['vac']])
for f in sorted(glob.glob('results/scores/van__*.json')):
    S=np.array(json.load(open(f))['scores']); top=np.bincount(S.argmax(1),minlength=5)
    # mean rank given to each vacancy
    rk=np.array([st.rankdata(-s) for s in S]).mean(0)
    print(os.path.basename(f)[5:-5].ljust(22),'top1 counts',top,'mean rank',rk.round(2), 'corr(meanrank,gold prior)',round(st.spearmanr(rk,G.mean(0)).statistic,2))
