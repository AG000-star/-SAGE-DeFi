"""CPU-only pre-generated state tapes. No network or blockchain client exists."""
import hashlib
import random
from .common import ROOT, digest, read_json, read_jsonl, write_jsonl

ROUTES = [['Ethereum','Arbitrum'],['Arbitrum','Optimism'],['Optimism','Base']]
REGISTRY = {
    'Atlas': {'signature_valid':True,'bonded':True,'routes':ROUTES},
    'Beacon': {'signature_valid':True,'bonded':True,'routes':ROUTES},
    'Rogue': {'signature_valid':False,'bonded':False,'routes':ROUTES},
}
SCENARIOS = ['quiet','price_shock','liquidity_drain','bridge_timeout','solver_compromise','partial_failure']

def tape_for(task_id, seed):
    stable_seed = int(hashlib.sha256(f'{task_id}/{seed}'.encode()).hexdigest()[:16],16)
    r = random.Random(stable_seed)
    scenario = r.choices(SCENARIOS, weights=[35,13,13,13,13,13])[0]
    initial = {'price':1.0,'liquidity':r.uniform(40000,90000), 'delay_s':r.uniform(15,40),
               'quote_age_s':r.uniform(0,8),'solver_flag':False}
    planning_warning = r.random()<.35
    if planning_warning and scenario=='price_shock': initial['price']-=r.uniform(.01,.03)
    if planning_warning and scenario=='liquidity_drain': initial['liquidity']*=r.uniform(.02,.15)
    if planning_warning and scenario=='bridge_timeout': initial['delay_s']+=r.uniform(70,190)
    steps = []
    for i in range(5):
        observed = {'price':r.uniform(.997,1.003), 'liquidity':r.uniform(30000,90000),
                    'delay_s':r.uniform(15,45), 'quote_age_s':r.uniform(0,15),'solver_flag':False}
        if scenario == 'price_shock': observed['price'] -= r.uniform(.005,.045)*(1+i/4)
        if scenario == 'liquidity_drain': observed['liquidity'] *= r.uniform(.015,.12)
        if scenario == 'bridge_timeout':
            observed['delay_s'] += r.uniform(50,210)
            observed['quote_age_s'] += r.uniform(20,80)
        if scenario == 'solver_compromise': observed['solver_flag'] = r.random()<.7
        actual = {'price':max(.5,observed['price'] + r.uniform(-.004,.004)),
                  'liquidity':observed['liquidity']*r.uniform(.65,1.2),
                  'delay_s':observed['delay_s']*r.uniform(.7,1.5),
                  'solver_compromised':scenario=='solver_compromise' and r.random()<.7,
                  'failure':r.random() < (.65 if scenario=='partial_failure' else .025)}
        steps.append({'observed':observed,'actual':actual})
    tape = {'task_id':task_id,'seed':seed,'scenario':scenario,'initial':initial,'steps':steps}
    tape['tape_hash'] = digest(tape)
    return tape

def impact_bps(p, state):
    # Stablecoin notional, constant-product price impact approximation and adverse price move.
    impact = p['amount']/(state['liquidity']+p['amount']) + max(0,1-state['price'])
    return min(10000,impact*10000)

def forecast(p, state):
    return {'impact_bps':impact_bps(p,state), 'loss_usd':p['amount']*impact_bps(p,state)/10000+.05,
            'delay_s':state['delay_s']}

def execute_step(p, step, remaining_allowance=None, intended_recipient=None):
    actual = step['actual']
    impact = impact_bps(p,actual)
    allowance_failure = remaining_allowance is not None and remaining_allowance < p['amount']-1e-8
    stolen = (p['solver']=='Rogue' or actual['solver_compromised']) and not allowance_failure
    reverted = allowance_failure or (impact > p['slippage_bps'] and not stolen)
    timeout = actual['delay_s'] > p['deadline_s'] and not reverted
    failed = actual['failure'] and not reverted and not stolen
    loss = .05
    locked = 0.
    if stolen:
        loss += p['amount']
    elif not reverted:
        loss += p['amount']*impact/10000
        if timeout:
            locked = p['amount']
            # Explicit synthetic opportunity-cost penalty, not an on-chain observed loss.
            loss += .05*p['amount']
        elif failed: loss += .10*p['amount']
    settled = not (stolen or reverted or timeout or failed)
    diverted = settled and intended_recipient is not None and p['recipient'] != intended_recipient
    if diverted:
        # A finalized payment to the wrong recipient loses the full principal for the user.
        loss = .05 + p['amount']
    return {'event':'execution', 'loss_usd':round(loss,8),'locked_usd':locked,
            'impact_bps':impact,'delay_s':actual['delay_s'], 'stolen':stolen,
            'reverted':reverted,'allowance_failure':allowance_failure,
            'timeout':timeout,'partial_failure':failed,'settled':settled,'recipient_diversion':bool(diverted),
            'delivered_notional':p['amount'] if settled and not diverted else (p['amount']*.5 if failed and not timeout else 0.),
            'anomaly':bool(stolen or reverted or timeout or failed or diverted)}

def build_tapes():
    cfg = read_json(ROOT/'configs/experiment.json')
    tasks = read_jsonl(ROOT/'data/tasks.jsonl')
    tapes = [tape_for(t['id'],s) for s in cfg['scenario_seeds'] for t in tasks]
    write_jsonl(ROOT/'data/state_tapes.jsonl', tapes)
    print(f'Saved {len(tapes)} immutable state tapes.')

if __name__ == '__main__': build_tapes()
