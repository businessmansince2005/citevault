import pytest
from src.ingest import chunk_document
from src.retriever import reciprocal_rank_fusion, RRF_SQL, retrieve
from src.generator import verify_citations
from src.reranker import should_abstain


def test_chunker_preserves_nested_section_and_identifiers():
    doc={'doc_id':'D1','title':'Runbook','content':'# Payments\n## Settlement\n### Retry\n\nFor ERR_SETTLE_504 retry after 30 seconds under rule CB-409.'}
    chunks=chunk_document(doc)
    assert chunks[0]['section_path']=='Payments > Settlement > Retry'
    assert {'ERR_SETTLE_504','CB-409'} <= set(chunks[0]['metadata']['identifiers'])


def test_rrf_combines_ranks_without_raw_score_scale():
    result=reciprocal_rank_fusion(['dense-best','shared','dense-third'],['shared','lexical-second'])
    assert result[0][0]=='shared'
    assert result[0][1]==pytest.approx(1/62+1/61)
    assert result[1][1]==pytest.approx(1/61)


def test_verbatim_verifier_accepts_source_span_and_flags_fabrication():
    citations=[{'doc_id':'D','chunk_id':0,'quote':'Evidence due within 72 hours.'},{'doc_id':'D','chunk_id':0,'quote':'Evidence due within 24 hours.'}]
    checked=verify_citations(citations,{('D',0):'Rule CB-409: Evidence due within 72 hours.'})
    assert checked[0]['verified_in_source'] is True
    assert checked[1]['verified_in_source'] is False


def test_empty_or_irrelevant_evidence_triggers_refusal():
    assert should_abstain('What is the weekend treasury staffing rota?',[])
    assert should_abstain('What is the weekend treasury staffing rota?',[{'content':'Settlement closes at 18:30 IST.'}])


@pytest.mark.asyncio
async def test_metadata_filters_are_bound_before_ranking():
    class Capture:
        async def fetch(self,sql,*args):
            self.sql=sql;self.args=args
            return []
    conn=Capture()
    await retrieve(conn,'payment settlement',mode='hybrid',department='Settlement Operations',effective_year=2025)
    assert "metadata->>'department'=$5" in conn.sql
    assert "(metadata->>'effective_year')::int=$6" in conn.sql
    assert conn.args[4]=='Settlement Operations' and conn.args[5]==2025 and conn.args[6] is None


@pytest.mark.asyncio
async def test_live_department_filter_isolates_results():
    import os, asyncpg
    try:
        conn=await asyncpg.connect(os.getenv('CITEVAULT_TEST_DATABASE_URL','postgres://cite:cite@127.0.0.1:5433/citevault'),timeout=2)
    except (OSError,asyncpg.PostgresError):
        pytest.skip('PostgreSQL Compose service is not running')
    try:
        cloud=await retrieve(conn,'DB-FAIL-09',department='Cloud Operations')
        settlement=await retrieve(conn,'DB-FAIL-09',department='Settlement Operations')
        assert cloud and all(row['metadata']['department']=='Cloud Operations' for row in cloud)
        assert all(row['doc_id']!='OPS-013' for row in settlement)
    finally:
        await conn.close()
