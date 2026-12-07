import re, os, json, httpx
from .reranker import interaction_score

def normalize_span(text):
    return ' '.join(text.casefold().split())

def verify_citations(citations, chunks):
    checked=[]
    for citation in citations:
        key=(citation.get('doc_id'),citation.get('chunk_id'))
        source=chunks.get(key,'')
        quote=citation.get('quote','')
        valid=bool(quote) and normalize_span(quote) in normalize_span(source)
        checked.append({**citation,'verified_in_source':valid})
    return checked

def extractive_answer(query, rows):
    if not rows:return None,[]
    best=rows[0]
    source_text=best['content'].split('\n',1)[-1]
    sentences=[x.strip() for x in re.split(r'(?<=[.!?])\s+|\n+',source_text) if x.strip()]
    quote=max(sentences,key=lambda s:interaction_score(query,s)) if sentences else best['content'].strip()
    if not quote: quote=best['content'].strip()
    citation={'doc_id':best['doc_id'],'chunk_id':best['chunk_index'],'section_path':best['section_path'],'quote':quote}
    return quote,[citation]

async def synthesize(query, rows):
    if os.getenv('EXTRACTIVE_FALLBACK','true').lower()=='true':return extractive_answer(query,rows)
    base=os.getenv('OLLAMA_BASE_URL')
    if not base: return extractive_answer(query,rows)
    quote,citations=extractive_answer(query,rows)
    prompt='Answer only from supplied evidence. If it does not answer the question, say insufficient evidence.\nQUESTION: '+query+'\nEVIDENCE: '+str([r['content'] for r in rows[:3]])
    async with httpx.AsyncClient(timeout=30) as client:
        response=await client.post(base.rstrip('/')+'/api/generate',json={'model':os.getenv('OLLAMA_MODEL','llama3.2'),'prompt':prompt,'stream':False})
        response.raise_for_status()
        answer=response.json().get('response','').strip()
    return (answer or quote),citations
