import argparse, asyncio, json, math, os, statistics, time
import httpx

BASE=os.getenv('CITEVAULT_URL','http://127.0.0.1:8001')
MODES=['lexical','dense','hybrid','hybrid_rerank']
REGIMES=['exact_identifier','conceptual_paraphrase','unanswerable_trap']

def summarize(rows):
    answerable=[r for r in rows if r['answerable']]
    hits=[]; reciprocal=[]; ndcgs=[]; valid=[]; refusal=[]; lat=[]
    for r in rows:
        rank=next((i+1 for i,d in enumerate(r['retrieved_doc_ids'][:5]) if d in r['relevant_doc_ids']),None)
        if r['answerable']:
            hits.append(bool(rank)); reciprocal.append(1/rank if rank else 0.0); ndcgs.append(1/math.log2(rank+1) if rank else 0.0)
            valid.append(bool(r['citations']) and all(c['verified_in_source'] for c in r['citations']))
        else:
            refusal.append(r['status']=='insufficient_evidence')
            valid.append(not r['citations'] or all(c['verified_in_source'] for c in r['citations']))
        lat.append(r['latency_ms'])
    ordered=sorted(lat)
    return {'queries':len(rows),'answerable_queries':len(answerable),'Recall@5':sum(hits)/len(hits) if hits else None,'MRR':statistics.mean(reciprocal) if reciprocal else None,'NDCG@10':statistics.mean(ndcgs) if ndcgs else None,'Citation Span Validity %':100*sum(valid)/len(valid) if valid else None,'Unanswerable Refusal Accuracy %':100*sum(refusal)/len(refusal) if refusal else None,'P50 Latency (ms)':statistics.median(ordered) if ordered else None,'P95 Latency (ms)':ordered[min(len(ordered)-1,math.ceil(.95*len(ordered))-1)] if ordered else None}

async def run(ci=False):
    gold=json.load(open('data/gold_eval.json')); all_results={}
    limits=httpx.Limits(max_connections=40,max_keepalive_connections=40)
    async with httpx.AsyncClient(timeout=60,limits=limits) as client:
        async def evaluate(mode,item):
            params={'q':item['query'],'mode':mode}
            search=await client.get(BASE+'/v1/search',params=params); search.raise_for_status()
            started=time.perf_counter(); response=await client.post(BASE+'/v1/query',json={'query':item['query'],'mode':mode}); latency=(time.perf_counter()-started)*1000; response.raise_for_status()
            result=response.json()
            return {**item,'mode':mode,'retrieved_doc_ids':[x['doc_id'] for x in search.json()['results']],'status':result['status'],'citations':result['citations'],'latency_ms':latency}
        for mode in MODES:
            sem=asyncio.Semaphore(16)
            async def bounded(item):
                async with sem:return await evaluate(mode,item)
            rows=await asyncio.gather(*(bounded(item) for item in gold))
            all_results[mode]={'overall':summarize(rows),'regimes':{regime:summarize([r for r in rows if r['regime']==regime]) for regime in REGIMES},'per_query':rows}
    result={'query_count':len(gold),'mode_count':len(MODES),'ci_thresholds':{'hybrid_rerank_recall_at_5':0.85,'hybrid_rerank_unanswerable_refusal_accuracy_percent':90.0},'modes':all_results}
    os.makedirs('artifacts',exist_ok=True)
    with open('artifacts/eval_results.json','w') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
    metrics=all_results['hybrid_rerank']['overall']
    return 1 if ci and ((metrics['Recall@5'] or 0)<0.85 or (metrics['Unanswerable Refusal Accuracy %'] or 0)<90) else 0

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--ci',action='store_true'); args=parser.parse_args()
    raise SystemExit(asyncio.run(run(args.ci)))
