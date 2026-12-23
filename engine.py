"""Curiosity AI: cost-sensitive sequential evidence collection for machine incidents."""
import math
import numpy as np
TITLE='Curiosity AI'
LABELS=['Bearing wear','Cooling fault','Power fault','Normal']
FEATURES=['vibration','heat','voltage_drop','noise','airflow_low','current_spike','lubrication_low','load_high']
COSTS=[2,1,3,1,2,4,3,1]
# Synthetic conditional likelihoods; learned again from generated training observations.
P=np.array([[.9,.5,.1,.8,.15,.35,.85,.4],[.25,.92,.1,.25,.88,.45,.2,.55],[.2,.25,.92,.25,.15,.88,.15,.5],[.12,.15,.1,.15,.1,.12,.1,.35]])
def generate(n,seed):
    rng=np.random.default_rng(seed);y=rng.choice(4,n,p=[.27,.25,.23,.25]);x=(rng.random((n,len(FEATURES)))<P[y]).astype(int);return x,y
def train(seed=11):
    x,y=generate(2400,seed)
    prior=(np.bincount(y,minlength=4)+1)/(len(y)+4)
    likelihood=np.array([(x[y==k].sum(axis=0)+1)/(sum(y==k)+2) for k in range(4)])
    return prior,likelihood
def posterior(prior,p,obs):
    pr=np.log(prior)
    for i,v in obs.items():pr+=np.log(p[:,i] if v else 1-p[:,i])
    pr=np.exp(pr-pr.max());return pr/pr.sum()
def demo():
    x,y=generate(1,47)
    return {'initial':{'heat':int(x[0,1])},'hidden':{k:int(v) for k,v in zip(FEATURES,x[0])},'truth':LABELS[y[0]],'budget':8,'threshold':.86,'error_cost':30,'benchmark_cases':120,'seed':202}
def acquisition(pr,p,obs,remaining,error_cost):
    score=[]
    for i in range(len(FEATURES)):
        if i in obs or COSTS[i]>remaining:continue
        prob=float(pr@p[:,i]);post1=pr*p[:,i]/prob;post0=pr*(1-p[:,i])/(1-prob)
        gain=(1-max(pr))-((prob*(1-max(post1)))+(1-prob)*(1-max(post0)))
        net=error_cost*gain-COSTS[i]
        score.append({'feature':FEATURES[i],'index':i,'cost':COSTS[i],'expected_error_reduction':round(float(gain),6),'net_value':round(float(net),6)})
    return sorted(score,key=lambda s:(-s['net_value'],s['cost'],s['index']))
def episode(prior,p,initial,hidden,budget,threshold,error_cost,strategy='adaptive',rng=None):
    obs=dict(initial);remaining=budget;trace=[];asked=[];last=[]
    while True:
        pr=posterior(prior,p,obs)
        last=acquisition(pr,p,obs,remaining,error_cost)
        if max(pr)>=threshold and strategy!='all':reason='Confidence threshold reached';break
        if not last:reason='No affordable evidence remains';break
        if strategy=='adaptive':
            # Allow an inexpensive exploration even if one-step decision value is zero:
            # entropy reduction favors synergistic probes. Stop if neither is informative.
            chosen=last[0]
            if chosen['net_value']<=0:
                entropy=lambda a:-float(np.sum(a*np.log(np.maximum(a,1e-15))))
                def info(s):
                    i=s['index'];q=float(pr@p[:,i]);a=pr*p[:,i]/q;b=pr*(1-p[:,i])/(1-q)
                    return (entropy(pr)-q*entropy(a)-(1-q)*entropy(b))/s['cost']
                chosen=max(last,key=info)
                if info(chosen)<.015:reason='No evidence offers sufficient marginal information';break
        elif strategy=='random':chosen=last[int(rng.integers(len(last)))]
        else:chosen=min(last,key=lambda s:s['index'])
        i=chosen['index']
        if hidden is None or i not in hidden:
            reason=f'Awaiting measurement: {FEATURES[i]}'
            return {'obs':obs,'spent':budget-remaining,'posterior':pr,'trace':trace,'reason':reason,'next':chosen,'last':last,'asked':asked,'prediction':None}
        obs[i]=hidden[i];remaining-=COSTS[i];asked.append(i)
        trace.append({'tool':'acquire_'+FEATURES[i],'reason':f'Cost {COSTS[i]}, expected net value {chosen["net_value"]:.2f}; observed {obs[i]}','status':'complete'})
    return {'obs':obs,'spent':budget-remaining,'posterior':pr,'trace':trace,'reason':reason,'next':None,'last':last,'asked':asked,'prediction':int(np.argmax(pr)) if max(pr)>=threshold else None}
def parse_obs(obj):
    if not isinstance(obj,dict) or any(k not in FEATURES or type(v)!=int or v not in (0,1) for k,v in obj.items()):raise ValueError('Evidence must map known feature names to 0 or 1')
    return {FEATURES.index(k):v for k,v in obj.items()}
def run(c):
    if not isinstance(c,dict) or 'initial' not in c:raise ValueError('Expected JSON object containing initial evidence (may be empty)')
    initial=parse_obs(c.get('initial',{}));hidden=None if c.get('hidden') is None else parse_obs(c['hidden'])
    if hidden is not None and any(k in hidden and hidden[k]!=v for k,v in initial.items()):raise ValueError('Hidden evidence conflicts with initial observations')
    b=c.get('budget',8);t=c.get('threshold',.86);cost=c.get('error_cost',30);n=c.get('benchmark_cases',120);seed=c.get('seed',202)
    for v,lo,hi,integer in [(b,0,30,True),(t,.26,.999,False),(cost,1,1000,False),(n,20,500,True),(seed,0,2**31-1,True)]:
        if type(v) not in ((int,) if integer else (int,float)) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid budget, threshold, error cost, benchmark size or seed')
    prior,p=train();res=episode(prior,p,initial,hidden,b,t,cost)
    x,y=generate(n,seed+100);rng=np.random.default_rng(seed);comparisons=[]
    for strat in ('adaptive','random','fixed','all'):
        total_cost=correct=accepted=0; brier=0.; incorrect=0
        for i,row in enumerate(x):
            ev={k:int(v) for k,v in enumerate(row)}
            z=episode(prior,p,{},ev,b if strat!='all' else sum(COSTS),t,cost,strat,rng)
            total_cost+=z['spent'];accepted+=z['prediction'] is not None;correct+=z['prediction']==int(y[i]);incorrect+=z['prediction'] is not None and z['prediction']!=int(y[i]); brier+=float(np.sum((z['posterior']-np.eye(4)[int(y[i])])**2))
        comparisons.append({'strategy':strat,'coverage_pct':round(100*accepted/n,2),'correct_all_pct':round(100*correct/n,2),'accuracy_accepted_pct':round(100*correct/accepted,2) if accepted else None,'mean_cost':round(total_cost/n,2),'wrong_all_pct':round(100*incorrect/n,2),'multiclass_brier':round(brier/n,5)})
    pr=res['posterior'];prediction=LABELS[res['prediction']] if res['prediction'] is not None else 'Abstain'
    return {'status':'Awaiting evidence' if res['next'] else 'Decision ready' if res['prediction'] is not None else 'Abstained','metrics':{'Decision':prediction,'Confidence %':round(100*float(max(pr)),2),'Evidence cost':res['spent'],'Budget remaining':b-res['spent'],'Benchmark cases':n},'summary':res['reason']+'. Model probabilities are learned from synthetic incidents, not calibrated factory risk.','trace':[{'tool':'posterior','reason':'Fit Laplace-smoothed likelihoods on independent synthetic training set','status':'complete'}]+res['trace']+[{'tool':'supervisor','reason':res['reason'],'status':'complete'}],'tables':{'Posterior':[{'cause':k,'probability':round(float(v),5)} for k,v in zip(LABELS,pr)],'Evidence':[{'feature':FEATURES[i],'observed':v,'cost':COSTS[i]} for i,v in res['obs'].items()],'Next candidate measurements':res['last'],'Policy benchmark':comparisons},'chart':{'title':'Posterior cause probabilities','labels':LABELS,'values':pr.round(5).tolist()},'limitations':['All incidents and evidence costs are generated; not validated on physical machinery.','Naive Bayes assumes conditional independence. Confidence threshold is not a formal safety guarantee.','Benchmark uses separate random draws from the same synthetic process. Random and fixed order use equal budget; all-features comparator has a larger budget.','Human operator supplies evidence when hidden is null. No live LLM or GPU.']}
