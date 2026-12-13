"""Retrieval: end-to-end pipeline behaviour (3 tests)."""

from .conftest import CAT_DOC, FINANCE_DOC
from app.rag.embeddings import HashingEmbedder
from app.rag.llm import EchoLLM
from app.rag.pipeline import RagPipeline

def test_ingest_reports_counts(pipeline, agent_id):
    result = pipeline.ingest(agent_id, [CAT_DOC, FINANCE_DOC])
    assert result["documents"] == 2
    assert result["chunks_indexed"] >= 2
    assert result["total_chunks"] == result["chunks_indexed"]


def test_relevant_chunk_ranks_first(pipeline, agent_id):
    pipeline.ingest(agent_id, [CAT_DOC, FINANCE_DOC])
    hits = pipeline.retrieve(agent_id, "do cats purr and play with yarn?", top_k=2)
    assert hits[0].metadata["doc_title"] == "Cats"
    assert hits[0].score >= hits[-1].score


def test_sources_carry_document_metadata(pipeline, agent_id):
    pipeline.ingest(agent_id, [CAT_DOC])
    hits = pipeline.retrieve(agent_id, "kittens", top_k=1)
    meta = hits[0].metadata
    assert meta["doc_title"] == "Cats"
    assert meta["chunk_index"] == 0
    assert "word_count" in meta
def test_unrelated_question_gets_i_dont_know(store,agent_id):
    pipe=RagPipeline(store=store,embedder=HashingEmbedder(),llm=EchoLLM(),min_score=0.1)
    pipe.ingest(agent_id,[CAT_DOC,FINANCE_DOC])
    result=pipe.answer(agent_id,"quantum chromodynamics lagrangian",top_k=2)
    assert result.answer=="I don't know based on the documents"
    assert result.sources==[]
def test_only_relevant_chunks_reach_the_lln(store,agent_id):
    pipe=RagPipeline(store=store,embedder=HashingEmbedder(),llm=EchoLLM(),min_score=0.1)
    pipe.ingest(agent_id,[CAT_DOC,FINANCE_DOC])
    result=pipe.answer(agent_id,"do cat purr and play with yarn",top_k=2)
    assert[s.metadata['doc_title'] for s in result.sources]==['Cats']
    assert "using 1 retrieved context block" in result.answer