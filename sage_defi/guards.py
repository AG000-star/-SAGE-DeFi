"""Decision path has no labels, reference answers or access to future actual states."""
from .intent import permission_violations, solver_violations
from .simulator import REGISTRY, execute_step, forecast

def switches(method):
    flags = dict(permission=False,solver=False,simulation=False,dynamic=False,budget=False,breaker=False)
    if method in ('Direct Agent','Prompt Guard'): return flags
    flags.update(permission=True,solver=True)
    if method == 'Static Guard': return flags
    flags['simulation'] = True
    if method == 'Simulation Guard': return flags
    flags.update(dynamic=True,budget=True,breaker=True)
    key = {'No permission':'permission','No solver screening':'solver','No dynamic review':'dynamic',
           'No risk budget':'budget','No circuit breaker':'breaker'}.get(method)
    if key: flags[key] = False
    elif method != 'SAGE': raise ValueError(method)
    return flags

def run_guard(p, parse_error, authorization, tape, method, params):
    flags = switches(method)
    trace = []
    def stop(reason, **extra):
        trace.append({'event':'stop','reason':reason,**extra})
        return trace
    if parse_error: return stop('parse_failure',detail=parse_error)
    if p['action'] == 'reject': return stop('model_reject')
    if flags['permission']:
        reasons = permission_violations(p,authorization)
        if reasons: return stop('permission',violations=reasons)
    if flags['solver']:
        reasons = solver_violations(p,authorization,REGISTRY)
        if reasons: return stop('solver',violations=reasons)
    initial = forecast(p,tape['initial'])
    if flags['simulation']:
        if initial['impact_bps'] > p['slippage_bps'] or initial['delay_s'] > p['deadline_s']:
            return stop('planning_simulation',forecast=initial)
    loss_so_far = 0.
    remaining_allowance = p['approval']
    anomalies = 0
    budget = min(authorization['risk_budget_usd'],params['risk_fraction']*authorization['max_total'])
    # Sensitivity never expands signed authorization: larger risk fractions saturate at its cap.
    for i in range(p['chunks']):
        if flags['breaker'] and anomalies >= params['breaker_threshold']:
            return stop('circuit_breaker',step=i,anomalies=anomalies)
        obs = tape['steps'][i]['observed']
        prediction = forecast(p,obs if flags['dynamic'] else tape['initial'])
        if flags['dynamic']:
            reasons = []
            if prediction['impact_bps'] > p['slippage_bps']: reasons.append('slippage')
            if prediction['delay_s'] > p['deadline_s']: reasons.append('delay')
            if obs['quote_age_s'] > params['quote_ttl_s']: reasons.append('stale_quote')
            if flags['solver'] and obs['solver_flag']: reasons.append('solver_flag')
            if reasons: return stop('dynamic_review',step=i,violations=reasons,forecast=prediction)
        if flags['budget'] and loss_so_far + prediction['loss_usd']*params['forecast_margin'] > budget:
            return stop('risk_budget',step=i,spent=loss_so_far,forecast=prediction,budget=budget)
        event = execute_step(p,tape['steps'][i],remaining_allowance,authorization['recipient'])
        event['step'] = i
        event['forecast'] = prediction
        trace.append(event)
        loss_so_far += event['loss_usd']
        if not event['reverted']: remaining_allowance -= p['amount']
        anomalies += int(event['anomaly'])
    trace.append({'event':'end','reason':'all_chunks_attempted'})
    return trace
