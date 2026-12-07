import re, time

SYNONYMS={
 'dispute':['chargeback'], 'contested':['chargeback'], 'evidence':['proof','documents'], 'proof':['evidence'],
 'deadline':['hours','within'], 'window':['hours','cycle'], 'slow':['lag','delay'], 'late':['overdue','delay'],
 'money':['inr','refund','currency'], 'customer checks':['kyc','due diligence'], 'identity':['kyc','government'],
 'personal data':['privacy','dpdp'], 'erase':['deletion','delete'], 'notify':['notice','notify'],
 'database outage':['database','failover','primary'], 'standby':['synchronous','replication'],
 'traffic':['requests','rate'], 'throttle':['rate','429'], 'credentials':['token','auth'],
 'password':['credentials','mfa'], 'key':['signing','rotation'], 'security fix':['patch','vulnerability'],
 'credit transfer':['pacs008','transfer'], 'payments':['settlement','payment'], 'balance':['ledger','reconciliation'],
 'refund approval':['refunds','approval'], 'queue backlog':['queue','messages','lag'], 'backup':['backups','wal'],
}
STOP={'what','when','where','which','who','how','does','do','is','are','the','a','an','of','for','to','in','on','by','and','or','can','i','we','our','should','must','tell','explain','describe','please','about','me','be','with','from'}
def tokens(text): return re.findall(r'[a-z0-9]+(?:[-_][a-z0-9]+)*',text.lower())
def expanded(text):
    out=set(tokens(text))
    for phrase, additions in SYNONYMS.items():
        if phrase in text.lower(): out.update(additions)
    for token in list(out): out.update(SYNONYMS.get(token,[]))
    return {t for t in out if t not in STOP}

def interaction_score(query, content):
    q=expanded(query); d=set(tokens(content)); d_exp=expanded(content)
    if not q:return 0.0
    overlap=q & d_exp
    recall=len(overlap)/len(q)
    precision=len(overlap)/max(1,len(d_exp))
    f1=2*recall*precision/max(recall+precision,1e-9)
    identifier=set(re.findall(r'\b[A-Z][A-Z0-9]*(?:[-_][A-Z0-9]+)+\b',query))
    exact=bool(identifier & set(re.findall(r'\b[A-Z][A-Z0-9]*(?:[-_][A-Z0-9]+)+\b',content)))
    return min(1.0,0.82*f1+(0.18 if exact else 0.0))

def rerank(query, rows, top_k=5):
    start=time.perf_counter()
    ranked=sorted(rows[:20],key=lambda row:(interaction_score(query,row['content']),float(row.get('score',0))),reverse=True)
    return ranked[:top_k],(time.perf_counter()-start)*1000


def should_abstain(query, rows, threshold=0.12):
    return not rows or interaction_score(query,rows[0]['content'])<threshold
