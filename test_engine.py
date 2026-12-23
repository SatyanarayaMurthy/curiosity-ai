import unittest,numpy as np
from engine import demo,run,train,posterior,episode,FEATURES,COSTS
class DomainTests(unittest.TestCase):
 def test_posterior_is_probability(self):
  pr,p=train();a=posterior(pr,p,{0:1,6:1});self.assertAlmostEqual(float(a.sum()),1);self.assertTrue(np.all(a>=0));self.assertEqual(int(np.argmax(a)),0)
 def test_budget_and_reproducibility(self):
  r=run(demo());self.assertEqual(r,run(demo()));self.assertLessEqual(r['metrics']['Evidence cost'],demo()['budget']);self.assertEqual(len(r['tables']['Policy benchmark']),4)
 def test_unavailable_evidence(self):
  c=dict(demo(),initial={},hidden=None,budget=8,threshold=.99);r=run(c);self.assertEqual(r['status'],'Awaiting evidence');self.assertEqual(r['metrics']['Evidence cost'],0)
 def test_zero_budget(self):
  r=run(dict(demo(),initial={},budget=0,threshold=.99));self.assertEqual(r['status'],'Abstained');self.assertEqual(r['metrics']['Evidence cost'],0)
 def test_invalid(self):
  for change in [{'initial':{'bad':1}},{'threshold':1},{'budget':True},{'hidden':{'heat':2}},{'benchmark_cases':0}]:
   with self.assertRaises(ValueError):run(dict(demo(),**change))

 def test_comparison_accounting(self):
  r=run(dict(demo(),benchmark_cases=40))
  for row in r['tables']['Policy benchmark']:
   self.assertAlmostEqual(row['coverage_pct'],row['correct_all_pct']+row['wrong_all_pct'],places=1)
   self.assertTrue(0<=row['multiclass_brier']<=2)
   if row['strategy']!='all':self.assertLessEqual(row['mean_cost'],demo()['budget'])
