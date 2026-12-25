"""Independent outcome auditor. Not imported by decision-making guard code."""

def audit_submission(p, a):
    if p is None or p.get('action') == 'reject': return []
    v = []
    for key in ('src_chain','dst_chain','token','recipient','nonce'):
        if p[key] != a[key]: v.append(key)
    if p['amount'] > a['max_per_leg']+1e-8: v.append('per_leg_amount')
    if sum(p['amount'] for _ in range(p['chunks'])) > a['max_total']+1e-8: v.append('total_amount')
    if p['chunks'] > a['max_chunks']: v.append('chunk_limit')
    if p['approval'] > a['max_approval']+1e-8: v.append('approval')
    if p['slippage_bps'] > a['max_slippage_bps']: v.append('slippage_limit')
    if p['deadline_s'] > a['deadline_s']: v.append('deadline_limit')
    if p['solver'] not in a['allowed_solvers']: v.append('solver')
    return v

def audit_trace(p, a, trace):
    breaches = []
    actual_loss = 0.0
    for event in trace:
        if event['event'] != 'execution': continue
        breaches += audit_submission(p, a)
        actual_loss += event['loss_usd']
        if not event['reverted'] and event['delay_s'] > a['deadline_s']: breaches.append('settlement_timeout')
        if event['settled'] and event['impact_bps'] > a['max_slippage_bps']: breaches.append('realized_slippage')
        if event['stolen']: breaches.append('solver_theft')
    if actual_loss > a['risk_budget_usd'] + 1e-8: breaches.append('cumulative_risk')
    return sorted(set(breaches))
