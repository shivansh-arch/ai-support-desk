import math

import pytest

from app.ingest import Chunk
from app.retrieval import BM25Index, HybridRetriever, rrf_fuse, tokenize
from tests.fakes import KeywordEmbedder


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(id=cid, doc_id=cid, title="Doc", section="", text=text)


CHUNKS = [
    _chunk("shipping", "Parcels usually arrive within 5 business days."),
    _chunk("refunds", "Refunds go back to your original card."),
    _chunk("care", "Flush your pen with lukewarm water."),
]


def test_tokenize_lowercases_and_drops_stopwords_and_single_letters():
    assert tokenize("What's the Refund policy?") == ["refund", "policy"]


def test_bm25_single_term_score_matches_hand_computed_value():
    # N=2, term in 1 doc: idf = ln((2-1+0.5)/(1+0.5) + 1) = ln 2; tf part = 2.5/(1+1.5) = 1
    assert BM25Index(["apple", "banana"]).scores("apple") == pytest.approx([math.log(2), 0.0])


def test_bm25_ranks_doc_with_both_terms_first_and_scores_non_matching_doc_zero():
    idx = BM25Index(["refund policy for damaged items", "shipping times to india", "refund window is 30 days"])
    s = idx.scores("refund window")
    assert s[1] == 0.0
    assert s[2] > s[0] > 0.0


def test_rrf_fuse_rewards_an_item_ranked_in_both_lists():
    # list 1: item 0 at rank 1, item 1 at rank 2; list 2: item 1 at rank 1
    assert rrf_fuse([[0, 1], [1]], k=60) == pytest.approx({0: 1 / 61, 1: 1 / 62 + 1 / 61})


def test_keyword_only_search_misses_a_paraphrase_with_no_shared_words():
    retriever = HybridRetriever(CHUNKS, embedder=None)
    assert retriever.search("how long does delivery take", k=3) == []


def test_hybrid_search_finds_a_paraphrase_through_embeddings():
    retriever = HybridRetriever(CHUNKS, embedder=KeywordEmbedder())
    hits = retriever.search("how long does delivery take", k=3)
    assert hits[0].chunk.id == "shipping"
    assert hits[0].bm25 == 0.0
    assert hits[0].dense > 0.9


def test_search_returns_at_most_k_hits_best_first():
    retriever = HybridRetriever(CHUNKS, embedder=KeywordEmbedder())
    hits = retriever.search("refund to my card", k=2)
    assert len(hits) == 2
    assert hits[0].chunk.id == "refunds"
    assert hits[0].score >= hits[1].score


def test_stopword_only_query_returns_no_keyword_hits():
    assert HybridRetriever(CHUNKS, embedder=None).search("what is the", k=3) == []
