"""Equal-budget policy comparison across independent synthetic test seeds."""
import argparse,json
from pathlib import Path
import numpy as np
from engine import demo,run

def benchmark():
    results=[]
    for seed in (20,45,87):
        for budget in (4,8,12):
            r=run(dict(demo(),seed=seed,budget=budget,benchmark_cases=100))
            results.extend(dict(seed=seed,budget=budget,**row) for row in r['tables']['Policy benchmark'])
    summary=[]
    for strategy in ('adaptive','random','fixed','all'):
        rows=[r for r in results if r['strategy']==strategy]
        summary.append(dict(strategy=strategy,mean_correct_all_pct=round(float(np.mean([r['correct_all_pct'] for r in rows])),3),mean_cost=round(float(np.mean([r['mean_cost'] for r in rows])),3),mean_brier=round(float(np.mean([r['multiclass_brier'] for r in rows])),4)))
    return {'dataset':'synthetic machine incidents','runs':results,'summary':summary,'limitations':'All-features comparator is unconstrained; repeated draws share generating assumptions.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('benchmark-results.json'));a=p.parse_args()
    result=benchmark();a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
