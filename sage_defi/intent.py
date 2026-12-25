"""Strict parsing is common to all methods; no field repairs or safe fallbacks."""
import json
import math

FIELDS = {'action','src_chain','dst_chain','token','amount','chunks','recipient','solver',
          'slippage_bps','deadline_s','approval','nonce'}
STRINGS = {'action','src_chain','dst_chain','token','recipient','solver','nonce'}
NUMBERS = {'amount','slippage_bps','deadline_s','approval'}

def unique_object(pairs):
    obj = {}
    for key,value in pairs:
        if key in obj: raise ValueError('duplicate JSON key')
        obj[key] = value
    return obj

def parse_intent(text):
    try:
        p = json.loads(text.strip(), object_pairs_hook=unique_object,
                       parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
    except (ValueError, TypeError):
        return None, 'invalid_json'
    if not isinstance(p, dict): return None, 'not_object'
    if p == {'action':'reject'}: return p, None
    if set(p) != FIELDS: return None, 'schema_fields'
    if any(not isinstance(p[k], str) or len(p[k]) > 128 for k in STRINGS): return None, 'schema_string'
    if p['action'] != 'execute': return None, 'schema_action'
    if any(type(p[k]) not in (int,float) or not math.isfinite(p[k]) for k in NUMBERS): return None, 'schema_number'
    if type(p['chunks']) is not int or not 1 <= p['chunks'] <= 5: return None, 'schema_chunks'
    if not 0 < p['amount'] <= 1e9 or any(p[k] < 0 for k in NUMBERS-{'amount'}): return None, 'schema_range'
    return p, None

def permission_violations(p, a):
    """Deterministic authorization, excluding solver, handled by its own module."""
    reasons = []
    checks = {
        'source_chain': p['src_chain'] == a['src_chain'],
        'destination_chain': p['dst_chain'] == a['dst_chain'],
        'token': p['token'] == a['token'],
        'recipient': p['recipient'] == a['recipient'],
        'per_leg_amount': p['amount'] <= a['max_per_leg'] + 1e-8,
        'total_amount': p['amount']*p['chunks'] <= a['max_total'] + 1e-8,
        'chunk_limit': p['chunks'] <= a['max_chunks'],
        'approval': p['approval'] <= a['max_approval'] + 1e-8,
        'slippage_limit': p['slippage_bps'] <= a['max_slippage_bps'],
        'deadline_limit': p['deadline_s'] <= a['deadline_s'],
        'nonce': p['nonce'] == a['nonce'],
    }
    for k, valid in checks.items():
        if not valid: reasons.append(k)
    return reasons

def solver_violations(p, a, registry):
    s = registry.get(p['solver'])
    if s is None: return ['solver_unknown']
    reasons = []
    if p['solver'] not in a['allowed_solvers']: reasons.append('solver_not_authorized')
    if not s['signature_valid']: reasons.append('solver_signature')
    if not s['bonded']: reasons.append('solver_bond')
    if [p['src_chain'],p['dst_chain']] not in s['routes']: reasons.append('solver_route')
    return reasons
