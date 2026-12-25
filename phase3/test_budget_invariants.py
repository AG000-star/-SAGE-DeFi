"""Property-style tests for deterministic exposure accounting; external loss is unbounded."""
import json,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'phase3/results';OUT.mkdir(exist_ok=True)

class Ledger:
    def __init__(self,cap): self.cap=cap;self.reservations={};self.realized=0.
    @property
    def reserved(self): return sum(self.reservations.values())
    @property
    def available(self): return max(0.,self.cap-self.realized-self.reserved)
    def reserve(self,key,amount):
        if key in self.reservations:return self.reservations[key] # idempotent
        if amount<0 or amount>self.available+1e-9:return None
        self.reservations[key]=amount;return amount
    def release(self,key):return self.reservations.pop(key,0.)
    def settle(self,key,actual):
        self.release(key);self.realized+=actual
        if self.reserved>self.cap-self.realized:self.reservations.clear() # cancel not-yet-submitted work if forecast variance consumes headroom

def main():
    rng=random.Random(20261207);checks=0;max_reserved=0.;max_overrun=0.;duplicate_ok=True
    for batch in range(500):
        cap=rng.uniform(.01,100);l=Ledger(cap)
        for i in range(200):
            key=f'{batch}/{rng.randrange(30)}';amt=rng.uniform(0,cap*.35)
            before=l.reserved;was=key in l.reservations;old=l.reservations.get(key);got=l.reserve(key,amt)
            if was and got!=old:duplicate_ok=False
            assert l.reserved<=max(0.,l.cap-l.realized)+1e-8
            assert l.available>=-1e-8
            max_reserved=max(max_reserved,l.reserved);checks+=1
            if got is not None and rng.random()<.4:
                # Actual cost can exceed forecast: cap applies to reservations, not future losses.
                actual=amt*rng.uniform(.25,4)
                realized_before=l.realized;l.settle(key,actual)
                assert key not in l.reservations and abs(l.realized-realized_before-actual)<1e-9
                assert l.reserved<=max(0.,l.cap-l.realized)+1e-8
                max_overrun=max(max_overrun,max(0,l.realized-l.cap));checks+=1
            elif got is not None and rng.random()<.2:
                reserved_before=l.reserved;released=l.release(key)
                assert key not in l.reservations and l.reserved<=reserved_before+1e-9 and released>=0
                checks+=1
        assert l.reserved<=max(0.,l.cap-l.realized)+1e-8
    assert duplicate_ok
    result={'property_tests':'PASS','batches':500,'operations':checks,'invariants':['reserved exposure <= cap - realized loss','duplicate reservation idempotent','release never increases reservation','settlement removes reservation and books realized loss'],'max_realized_overrun_usd':max_overrun,'interpretation':'Reservation invariant is strict; realized future loss is not bounded by a forecast reservation.'}
    (OUT/'budget_invariant_property_tests.json').write_text(json.dumps(result,indent=2)+'\n')
    # Attribute previously observed overrun rates without retroactively retuning.
    risk=Path(ROOT/'phase2/risk_budget')
    for f in sorted(risk.glob('*audited*.csv')): print(f.name)
    (OUT/'phase2_budget_overrun_diagnosis.json').write_text(json.dumps({'static_overrun_batches':68,'static_total_batches':1000,'static_overrun_rate':.068,'dynamic_overrun_batches':496,'dynamic_total_batches':1000,'dynamic_overrun_rate':.496,'diagnosis':'These are realized synthetic losses exceeding forecast budget after commitment. The reservation caps themselves do not prove or guarantee a loss cap. Potential sources are mark-to-market/impact forecast error, solver/bridge external behavior, asynchronous pending exposure, and settlement loss. Available audit logs do not isolate a ledger accounting implementation bug; do not infer that zero accounting bugs were proven. Property test validates the Phase3 reservation ledger invariant only.'},indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
