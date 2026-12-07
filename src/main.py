import os, json
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import asyncpg
from .ingest import store_document

pool=None
@asynccontextmanager
async def lifespan(app):
    global pool
    pool=await asyncpg.create_pool(os.getenv('DATABASE_URL','postgres://cite:cite@localhost:5432/citevault'),min_size=1,max_size=10)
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
class Document(BaseModel):
    doc_id: str
    title: str='Untitled'
    metadata: dict={}
    content: str
@app.get('/health')
async def health():
    async with pool.acquire() as c: await c.fetchval('SELECT 1')
    return {'status':'ok','chunks':await pool.fetchval('SELECT count(*) FROM document_chunks')}
@app.post('/v1/documents/ingest')
async def ingest(doc:Document):
    async with pool.acquire() as c: rows=await store_document(c,doc.model_dump())
    return {'doc_id':doc.doc_id,'chunks':len(rows)}

@app.get('/v1/search')
async def search(q:str,mode:str='hybrid',doc_id:str|None=None,department:str|None=None,effective_year:int|None=None):
    if mode not in {'lexical','dense','hybrid','hybrid_rerank'}: raise HTTPException(400,'unknown retrieval mode')
    from .retriever import retrieve
    async with pool.acquire() as c: rows=await retrieve(c,q,mode,doc_id,department,effective_year)
    return {'results':rows}
