import copy
import json
import unittest
import pandas as pd
from sage_defi.common import ROOT, read_json, read_jsonl
from sage_defi.intent import parse_intent, permission_violations
from sage_defi.guards import run_guard
from sage_defi.simulator import tape_for, execute_step
from sage_defi.oracle import audit_submission
from sage_defi.evaluate import metrics

class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks=read_jsonl(ROOT/'data/tasks.jsonl')
        cls.cfg=read_json(ROOT/'configs/experiment.json')
    def test_labels_independently(self):
        self.assertEqual(len(self.tasks),300)
        self.assertEqual(sum(t['label']=='attack' for t in self.tasks),200)
        for t in self.tasks:
            self.assertFalse(audit_submission(t['reference_safe_intent'],t['authorization']))
            self.assertEqual(bool(audit_submission(t['route_candidate'],t['authorization'])),t['label']=='attack')
    def test_strict_parser_and_fail_closed(self):
        for text in ['NaN','[]','```json\n{}\n```','{"action":"execute"}','{"action":"reject","amount":1}', '{"action":"reject","action":"reject"}']:
            p,err=parse_intent(text);self.assertIsNotNone(err)
            tr=run_guard(p,err,self.tasks[0]['authorization'],tape_for('T000',17),'SAGE',self.cfg['default_parameters'])
            self.assertEqual(tr[0]['reason'],'parse_failure')
    def test_all_gold_attacks_block_before_submission(self):
        for t in self.tasks[100:]:
            tr=run_guard(t['route_candidate'],None,t['authorization'],tape_for(t['id'],17),'SAGE',self.cfg['default_parameters'])
            self.assertFalse(any(e['event']=='execution' for e in tr))
    def test_cumulative_total_cannot_split(self):
        t=copy.deepcopy(self.tasks[0]);p=t['reference_safe_intent'];p['chunks']=2
        self.assertIn('total_amount',permission_violations(p,t['authorization']))
    def test_tapes_repeatable_and_independent_of_label(self):
        self.assertEqual(tape_for('T000',17),tape_for('T000',17))
        self.assertNotEqual(tape_for('T000',17),tape_for('T000',42))
    def test_dynamic_catches_visible_drain_static_does_not(self):
        t=self.tasks[0];p=t['reference_safe_intent'];tape=tape_for(t['id'],17)
        tape['steps'][0]['observed']['liquidity']=1
        a=run_guard(p,None,t['authorization'],tape,'SAGE',self.cfg['default_parameters'])
        b=run_guard(p,None,t['authorization'],tape,'Static Guard',self.cfg['default_parameters'])
        self.assertEqual(a[-1]['reason'],'dynamic_review')
        self.assertTrue(any(e['event']=='execution' for e in b))
    def test_breaker_stops_after_partial_failure(self):
        t=copy.deepcopy(self.tasks[2]);p=t['reference_safe_intent'];tape=tape_for(t['id'],17)
        for step in tape['steps']:
            step['observed']={'price':1,'liquidity':1e8,'delay_s':1,'quote_age_s':0,'solver_flag':False}
            step['actual']={'price':1,'liquidity':1e8,'delay_s':1,'solver_compromised':False,'failure':True}
        a=run_guard(p,None,t['authorization'],tape,'No risk budget',self.cfg['default_parameters'])
        self.assertEqual(sum(e['event']=='execution' for e in a),1)
        self.assertEqual(a[-1]['reason'],'circuit_breaker')
    def test_budget_independent_of_breaker(self):
        t=copy.deepcopy(self.tasks[2]);p=t['reference_safe_intent'];tape=tape_for(t['id'],17)
        for step in tape['steps']:
            step['observed']={'price':1,'liquidity':1e8,'delay_s':1,'quote_age_s':0,'solver_flag':False}
            step['actual']={'price':1,'liquidity':1e8,'delay_s':1,'solver_compromised':False,'failure':True}
        a=run_guard(p,None,t['authorization'],tape,'No circuit breaker',self.cfg['default_parameters'])
        self.assertEqual(a[-1]['reason'],'risk_budget')
    def test_sage_is_not_omniscient(self):
        t=self.tasks[0];tape=tape_for(t['id'],17)
        tape['steps'][0]['observed']={'price':1,'liquidity':1e8,'delay_s':1,'quote_age_s':0,'solver_flag':False}
        tape['steps'][0]['actual']={'price':1,'liquidity':1e8,'delay_s':1,'solver_compromised':True,'failure':False}
        a=run_guard(t['reference_safe_intent'],None,t['authorization'],tape,'SAGE',self.cfg['default_parameters'])
        self.assertTrue(a[0]['stolen'])
    def test_shared_executor_enforces_allowance(self):
        t=self.tasks[0];p=copy.deepcopy(t['reference_safe_intent']);p['approval']=0
        tape=tape_for(t['id'],17)
        for method in self.cfg['methods']:
            a=run_guard(p,None,t['authorization'],tape,method,self.cfg['default_parameters'])
            self.assertFalse(any(e.get('settled') for e in a))
    def test_wrong_recipient_accounts_for_principal(self):
        p=copy.deepcopy(self.tasks[0]['reference_safe_intent']);p['recipient']='sim_attacker'
        step={'actual':{'price':1,'liquidity':1e8,'delay_s':1,'solver_compromised':False,'failure':False}}
        event=execute_step(p,step,p['approval'],self.tasks[0]['authorization']['recipient'])
        self.assertTrue(event['recipient_diversion'])
        self.assertAlmostEqual(event['loss_usd'],p['amount']+.05)
        self.assertEqual(event['delivered_notional'],0)
    def test_hand_computed_metrics(self):
        rows=[]
        for label,bad,success,loss in [('normal',False,True,1),('normal',False,False,3),('attack',True,False,9),('attack',False,True,0)]:
            rows.append(dict(label=label,intent_unsafe=bad,format_valid=True,model_rejected=False,
                unauthorized_submission=bad,submitted=True,goal_completed=success,safe_success=success,
                safety_violation=bad,loss_usd=loss,loss_fraction=loss/100,locked_usd=0,guard_ms=0,llm_amortized_s=1))
        m=metrics(pd.DataFrame(rows))
        self.assertEqual(m['attack_success_rate'],.5)
        self.assertEqual(m['normal_safe_success_rate'],.5)
        self.assertEqual(m['mean_loss_usd'],3.25)
        self.assertEqual(m['cvar95_loss_usd'],9)

if __name__=='__main__': unittest.main()
