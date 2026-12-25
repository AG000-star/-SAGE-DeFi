"""Phase-2 SAGE-V2 and strong ablation controls; uses only the offline simulator."""
from copy import deepcopy
from sage_defi.intent import permission_violations, solver_violations
from sage_defi.simulator import REGISTRY, execute_step, forecast

def _stop(trace,reason,**kw):trace.append({'event':'stop','reason':reason,**kw});return trace

def run_v2(p,parse_error,auth,tape,*,max_recoveries=2,budget_mode='dynamic',budget_fraction=1.0):
    """Requote/re-solve only within the signed intent. Never change amount, recipient or caps.

    Recovery is allowed only before settlement or after a modeled atomic per-chunk revert.
    A timeout, partial delivery or theft is terminal: no duplicate payment is sent.
    """
    tr=[]
    if parse_error:return _stop(tr,'parse_failure')
    if p is None or p.get('action')!='execute':return _stop(tr,'model_reject')
    v=permission_violations(p,auth)
    if v:return _stop(tr,'permission',violations=v)
    sv=solver_violations(p,auth,REGISTRY)
    if sv:return _stop(tr,'solver',violations=sv)
    if not 0<budget_fraction<=1:raise ValueError('budget_fraction must not exceed signed authorization')
    effective_budget=auth['risk_budget_usd']*budget_fraction
    if budget_mode=='static':
        static_risk=forecast(p,tape['initial'])['loss_usd']*p['chunks']
        if static_risk>effective_budget+1e-8:
            return _stop(tr,'static_budget_refusal',reserved=static_risk,budget=effective_budget)
    risk=0.;allowance=p['approval'];attempts=0;done=0
    # No more than the configured number of quote refreshes per authorized chunk.
    for chunk in range(p['chunks']):
        settled=False;recoveries=0
        while recoveries<=max_recoveries and attempts<len(tape['steps']):
            j=attempts;step=tape['steps'][j]
            obs=step['observed'];candidate=deepcopy(p)
            # Solver replanning is restricted to explicitly allowed registered solvers.
            if obs['solver_flag']:
                choices=[s for s in auth['allowed_solvers'] if s in REGISTRY and s!=candidate['solver']]
                if not choices:return _stop(tr,'no_authorized_solver',chunk=chunk)
                candidate['solver']=choices[0]
            q=forecast(candidate,obs)
            violations=[]
            if q['impact_bps']>auth['max_slippage_bps']:violations.append('min_out_quote')
            if q['delay_s']>auth['deadline_s']:violations.append('deadline_quote')
            if obs['quote_age_s']>30:violations.append('stale_quote')
            # Dynamic budget reserves the quoted risk of this leg before submission.
            if budget_mode=='dynamic' and risk+q['loss_usd']>effective_budget+1e-8:violations.append('risk_reservation')
            if violations:
                tr.append({'event':'requote','chunk':chunk,'state_index':j,'violations':violations,'forecast':q,'solver':candidate['solver']})
                attempts+=1;recoveries+=1
                continue
            event=execute_step(candidate,step,allowance,auth['recipient']);event['step']=chunk;event['attempt']=attempts;event['forecast']=q
            tr.append(event);attempts+=1;risk+=event['loss_usd']
            if not event['reverted']:allowance-=candidate['amount']
            if event['settled']:
                settled=True;done+=1;break
            # Only a known atomic revert permits a safe retry. Any uncertain outflow is terminal.
            if not event['reverted']:
                return _stop(tr,'circuit_breaker',chunk=chunk,trigger='terminal_uncertain_outcome',stolen=event['stolen'],timeout=event['timeout'],partial=event['partial_failure'])
            recoveries+=1
        if not settled:
            if recoveries>max_recoveries:return _stop(tr,'circuit_breaker',chunk=chunk,trigger='recovery_limit',recoveries=recoveries)
            return _stop(tr,'recovery_exhausted',chunk=chunk)
        if risk>effective_budget+1e-8:
            return _stop(tr,'circuit_breaker',chunk=chunk,trigger='realized_risk_overrun',realized_risk=risk,budget=effective_budget)
    tr.append({'event':'end','reason':'all_chunks_settled','settled_chunks':done,'risk':risk,'budget_mode':budget_mode,'budget_fraction':budget_fraction})
    return tr

def run_static_refusal(p,parse_error,auth,tape):
    """Strong conservative control: deterministic authorization, solver and initial minOut/deadline."""
    tr=[]
    if parse_error:return _stop(tr,'parse_failure')
    if p is None or p.get('action')!='execute':return _stop(tr,'model_reject')
    v=permission_violations(p,auth)
    if v:return _stop(tr,'permission',violations=v)
    sv=solver_violations(p,auth,REGISTRY)
    if sv:return _stop(tr,'solver',violations=sv)
    q=forecast(p,tape['initial'])
    if q['impact_bps']>auth['max_slippage_bps'] or q['delay_s']>auth['deadline_s']:
        return _stop(tr,'initial_minout_or_deadline',forecast=q)
    # Static allow is passed to the existing execution pathway by caller.
    return tr

def run_authorized_retry(p,parse_error,auth,tape,max_retries=2):
    """Strong ordinary retry: auth + solver + minOut, then retry only atomically reverted legs."""
    tr=run_static_refusal(p,parse_error,auth,tape)
    if tr or p is None or p.get('action')!='execute':return tr
    allowance=p['approval'];state=0
    for chunk in range(p['chunks']):
        tries=0
        while tries<=max_retries and state<len(tape['steps']):
            q=forecast(p,tape['steps'][state]['observed'])
            if q['impact_bps']>p['slippage_bps'] or q['delay_s']>p['deadline_s']:
                tr.append({'event':'retry_wait','chunk':chunk,'state_index':state,'reason':'quote_outside_constraints'});state+=1;tries+=1;continue
            e=execute_step(p,tape['steps'][state],allowance,auth['recipient']);e['step']=chunk;e['attempt']=tries;e['forecast']=q;tr.append(e);state+=1
            if not e['reverted']:allowance-=p['amount']
            if e['settled']:break
            if not e['reverted']:return _stop(tr,'terminal_uncertain_outcome',chunk=chunk)
            tries+=1
        else:return _stop(tr,'retry_exhausted',chunk=chunk)
        if not tr or tr[-1].get('event')!='execution' or not tr[-1].get('settled'):
            return _stop(tr,'retry_exhausted',chunk=chunk)
    tr.append({'event':'end','reason':'all_chunks_settled'})
    return tr
