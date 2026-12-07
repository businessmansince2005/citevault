from .ingest import embed
import re, json
from .reranker import expanded

RRF_SQL="""
WITH filtered AS (
 SELECT doc_id,chunk_index,section_path,content,metadata,embedding,search_tsv
 FROM document_chunks
 WHERE ($4::text IS NULL OR doc_id=$4)
   AND ($5::text IS NULL OR metadata->>'department'=$5)
   AND ($6::int IS NULL OR (metadata->>'effective_year')::int=$6)
), dense AS (
 SELECT doc_id,chunk_index,row_number() OVER(ORDER BY embedding <=> $1::vector) AS rank
 FROM filtered ORDER BY embedding <=> $1::vector LIMIT 30
), lexical AS (
 SELECT doc_id,chunk_index,row_number() OVER(ORDER BY CASE WHEN $7::text IS NOT NULL AND content ILIKE '%'||$7||'%' THEN 0 ELSE 1 END,ts_rank_cd(search_tsv,websearch_to_tsquery('english',$2)) DESC) AS rank
 FROM filtered WHERE search_tsv @@ websearch_to_tsquery('english',$2) OR ($7::text IS NOT NULL AND content ILIKE '%'||$7||'%')
 ORDER BY CASE WHEN $7::text IS NOT NULL AND content ILIKE '%'||$7||'%' THEN 0 ELSE 1 END,ts_rank_cd(search_tsv,websearch_to_tsquery('english',$2)) DESC LIMIT 30
), fused AS (
 SELECT COALESCE(d.doc_id,l.doc_id) doc_id,COALESCE(d.chunk_index,l.chunk_index) chunk_index,
        d.rank dense_rank,l.rank lexical_rank,
        COALESCE(1.0/(60+d.rank),0)+COALESCE(1.0/(60+l.rank),0) rrf_score
 FROM dense d FULL OUTER JOIN lexical l USING(doc_id,chunk_index)
), selected AS (
 SELECT f.*,c.section_path,c.content,c.metadata,
        CASE WHEN $3='dense' THEN COALESCE(1.0/(60+dense_rank),0)
             WHEN $3='lexical' THEN COALESCE(1.0/(60+lexical_rank),0)
             ELSE rrf_score END score
 FROM fused f JOIN filtered c USING(doc_id,chunk_index)
)
SELECT * FROM selected WHERE ($3!='lexical' OR lexical_rank IS NOT NULL)
 ORDER BY score DESC LIMIT 30
"""

def reciprocal_rank_fusion(dense_ids, lexical_ids, k=60):
    scores={}
    for rank,ident in enumerate(dense_ids,1): scores[ident]=scores.get(ident,0)+1/(k+rank)
    for rank,ident in enumerate(lexical_ids,1): scores[ident]=scores.get(ident,0)+1/(k+rank)
    return sorted(scores.items(),key=lambda item:(-item[1],str(item[0])))

async def retrieve(conn, query, mode='hybrid', doc_id=None, department=None, effective_year=None, limit=30):
    vector='['+','.join(f'{x:.8f}' for x in embed(' '.join(expanded(query))))+']'
    identifier=next(iter(re.findall(r'\b[A-Z][A-Z0-9]*(?:[-_][A-Z0-9]+)+\b',query)),None)
    rows=await conn.fetch(RRF_SQL,vector,query,mode,doc_id,department,effective_year,identifier)
    output=[]
    for row in rows[:limit]:
        item=dict(row)
        if isinstance(item.get('metadata'),str): item['metadata']=json.loads(item['metadata'])
        output.append(item)
    return output
