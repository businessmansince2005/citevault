import re, hashlib


def embed(text, dimensions=384):
    vec=[0.0]*dimensions
    terms=re.findall(r'[a-z0-9]+(?:[-_][a-z0-9]+)*',text.lower())
    try:
        from .reranker import expanded
        terms.extend(expanded(text))
    except ImportError:
        pass
    for term in terms:
        idx=int.from_bytes(hashlib.blake2b(term.encode(),digest_size=4).digest(),'big')%dimensions
        vec[idx]+=1.0
    norm=sum(v*v for v in vec)**0.5 or 1.0
    return [v/norm for v in vec]

def chunk_document(doc, max_chars=1100):
    text=doc.get('content',''); doc_id=doc.get('doc_id') or hashlib.sha1(text.encode()).hexdigest()[:12]
    chunks=[]; headings=[]; block=[]
    def flush():
        nonlocal block
        body='\n'.join(block).strip(); block=[]
        content=(' > '.join(headings)+'\n'+body).strip() if body else ''
        if content:
            ids=sorted(set(re.findall(r'\b[A-Z][A-Z0-9]*(?:[-_][A-Z0-9]+)+\b',content)))
            chunks.append({'doc_id':doc_id,'chunk_index':len(chunks),'section_path':' > '.join(headings) or doc.get('title','Untitled'),'content':content,'metadata':{**doc.get('metadata',{}),'identifiers':ids,'title':doc.get('title','')}})
    for line in text.splitlines():
        match=re.match(r'^(#{1,6})\s+(.+?)\s*#*$',line)
        if match:
            flush(); level=len(match.group(1)); headings=headings[:level-1]+[match.group(2)]; continue
        if not line.strip():
            flush(); continue
        if block and sum(map(len,block))+len(line)>max_chars: flush()
        block.append(line)
    flush()
    return chunks

async def store_document(conn, doc):
    rows=chunk_document(doc)
    for row in rows:
        vector='['+','.join(f'{v:.8f}' for v in embed(row['content']))+']'
        await conn.execute("""INSERT INTO document_chunks(doc_id,chunk_index,section_path,content,metadata,embedding,search_tsv)
        VALUES($1,$2,$3,$4,$5::jsonb,$6::vector,to_tsvector('english',$4))
        ON CONFLICT(doc_id,chunk_index) DO UPDATE SET section_path=EXCLUDED.section_path,content=EXCLUDED.content,metadata=EXCLUDED.metadata,embedding=EXCLUDED.embedding,search_tsv=EXCLUDED.search_tsv""",row['doc_id'],row['chunk_index'],row['section_path'],row['content'],__import__('json').dumps(row['metadata']),vector)
    return rows
