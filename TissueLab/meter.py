"""Keep billing counters distinct from server rate limits and context capacity."""
import time, re, math

def options(model):
    raw=model.get('supported_reasoning_levels') or model.get('supported_reasoning_efforts') or model.get('reasoning_efforts') or model.get('supportedReasoningEfforts') or []
    efforts=[]
    for entry in raw if isinstance(raw,list) else []:
        value=entry.get('effort',entry.get('reasoning_effort',entry.get('reasoningEffort'))) if isinstance(entry,dict) else entry
        if isinstance(value,str) and re.fullmatch('[a-z0-9_-]{1,32}',value) and value not in efforts:efforts.append(value)
    default=model.get('default_reasoning_level') or model.get('default_reasoning_effort') or model.get('defaultReasoningEffort')
    return {'id':model['slug'],'name':model.get('display_name') or model['slug'],'efforts':efforts,
        'default':default if default in efforts else None}

def integer(n):
    return n if type(n) is int and n>=0 else None

def counts(usage):
    u=usage if isinstance(usage,dict) else {}
    i=integer(u.get('input_tokens'));o=integer(u.get('output_tokens'))
    total=integer(u.get('total_tokens'))
    if total is None and None not in (i,o):total=i+o
    return dict(input=i,output=o,total=total,
        reasoning=integer((u.get('output_tokens_details') or {}).get('reasoning_tokens')),
        cached=integer((u.get('input_tokens_details') or {}).get('cached_tokens')))

def aggregate(calls,demo=False):
    def total(k):
        if demo:return 0
        if not calls or any(c[k] is None for c in calls):return None
        return sum(c[k] for c in calls)
    return dict(**{k:total(k) for k in ['input','output','total','reasoning','cached']},
        reported=sum(c['total'] or 0 for c in calls),known=sum(c['total'] is not None for c in calls),
        requests=len(calls),steps=[dict(c) for c in calls])

def rate_snapshot(headers):
    h={k.lower():str(v) for k,v in headers.items()}
    v=h.get('x-ratelimit-remaining-tokens','')
    if not v.isdecimal():return None
    reset=h.get('x-ratelimit-reset-tokens','')
    parts=re.findall(r'(\d+(?:\.\d+)?)(ms|s|m|h|d)',reset)
    seconds=sum(float(n)*{'ms':.001,'s':1,'m':60,'h':3600,'d':86400}[u] for n,u in parts)
    now=time.time()
    return dict(remaining=int(v),observed=int(now),expires=math.ceil(now+min(86400,seconds or 60)),
        reset=reset if parts else None)

