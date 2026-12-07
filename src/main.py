import os, json, asyncio
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query as QueryParam
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncpg
from .ingest import store_document

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static"
pool=None
@asynccontextmanager
async def lifespan(app):
    global pool
    error=None
    for attempt in range(30):
        try:
            pool=await asyncpg.create_pool(os.getenv('DATABASE_URL','postgres://cite:cite@localhost:5432/citevault'),min_size=1,max_size=10)
            break
        except (OSError,asyncpg.PostgresError) as exc:
            error=exc
            if attempt==29: raise
            await asyncio.sleep(min(0.2*(attempt+1),2))
    async with pool.acquire() as c:
        await c.execute('CREATE EXTENSION IF NOT EXISTS vector')
        await c.execute('''CREATE TABLE IF NOT EXISTS document_chunks(doc_id text NOT NULL,chunk_index int NOT NULL,section_path text NOT NULL,content text NOT NULL,metadata jsonb NOT NULL DEFAULT '{}'::jsonb,embedding vector(384) NOT NULL,search_tsv tsvector NOT NULL,PRIMARY KEY(doc_id,chunk_index))''')
        await c.execute('CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON document_chunks USING hnsw(embedding vector_cosine_ops)')
        await c.execute('CREATE INDEX IF NOT EXISTS chunks_search_gin ON document_chunks USING gin(search_tsv)')
    async with pool.acquire() as c:
        for doc in json.load(open('data/corpus/knowledge_base.json')): await store_document(c,doc)
    yield
    await pool.close()
app=FastAPI(title='citevault',lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[item.strip() for item in os.getenv('CORS_ORIGINS','').split(',') if item.strip()], allow_credentials=False, allow_methods=['GET','POST'], allow_headers=['Content-Type'])


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


class Document(BaseModel):
    doc_id: str
    title: str='Untitled'
    metadata: dict={}
    content: str
@app.get('/health')
async def health():
    if pool is None:
        return {'status':'degraded','database':'disconnected','chunks':0}
    try:
        async with pool.acquire() as c: await c.fetchval('SELECT 1')
        return {'status':'ok','database':'connected','chunks':await pool.fetchval('SELECT count(*) FROM document_chunks')}
    except (OSError, asyncpg.PostgresError):
        return {'status':'degraded','database':'disconnected','chunks':0}
@app.post('/v1/documents/ingest')
async def ingest(doc:Document):
    async with pool.acquire() as c: rows=await store_document(c,doc.model_dump())
    return {'doc_id':doc.doc_id,'chunks':len(rows)}

@app.get('/v1/search')
async def search(q:str,mode:str='hybrid',doc_id:str|None=None,department:str|None=None,effective_year:int|None=None,limit:int=QueryParam(default=5,ge=1,le=20)):
    if mode not in {'lexical','dense','hybrid','hybrid_rerank'}: raise HTTPException(400,'unknown retrieval mode')
    from .retriever import retrieve
    async with pool.acquire() as c: rows=await retrieve(c,q,mode,doc_id,department,effective_year)
    if mode=='hybrid_rerank':
        from .reranker import rerank
        rows,_=rerank(q,rows,limit)
    else: rows=rows[:limit]
    return {'results':rows}

class Query(BaseModel):
    query: str
    mode: str='hybrid_rerank'
    top_k: int=5
    doc_id: str|None=None
    department: str|None=None
    effective_year: int|None=None

@app.post('/v1/query')
async def query(body:Query):
    import time
    from .retriever import retrieve
    from .reranker import rerank,should_abstain
    from .generator import synthesize,verify_citations
    if body.mode not in {'lexical','dense','hybrid','hybrid_rerank'}: raise HTTPException(400,'unknown retrieval mode')
    started=time.perf_counter(); breakdown={'retrieval':0.0,'rerank':0.0,'generation':0.0}
    async with pool.acquire() as c:
        t=time.perf_counter(); rows=await retrieve(c,body.query,body.mode,body.doc_id,body.department,body.effective_year); breakdown['retrieval']=(time.perf_counter()-t)*1000
        if body.mode=='hybrid_rerank':
            candidates,breakdown['rerank']=rerank(body.query,rows,max(1,min(body.top_k,20)))
        else:candidates=rows[:max(1,min(body.top_k,20))]
        threshold=float(os.getenv('MIN_CONFIDENCE_THRESHOLD','0.12'))
        if should_abstain(body.query,candidates,threshold):
            total=(time.perf_counter()-started)*1000
            return {'status':'insufficient_evidence','answer':None,'citations':[],'latency_breakdown_ms':{**breakdown,'total':total}}
        t=time.perf_counter(); answer,citations=await synthesize(body.query,candidates); breakdown['generation']=(time.perf_counter()-t)*1000
        source={(r['doc_id'],r['chunk_index']):r['content'] for r in candidates}
        citations=verify_citations(citations,source)
        citations=[c for c in citations if c['verified_in_source']]
        if not citations:
            total=(time.perf_counter()-started)*1000
            return {'status':'insufficient_evidence','answer':None,'citations':[],'latency_breakdown_ms':{**breakdown,'total':total}}
        total=(time.perf_counter()-started)*1000
        return {'status':'answered','answer':answer,'citations':citations,'latency_breakdown_ms':{**breakdown,'total':total}}
