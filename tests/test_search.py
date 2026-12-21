from app.search import bm25_rank, reciprocal_rank_fusion, tokenize

DOCS = [
    "Gemini 2.5 Flash improves speed",
    "Granite models use the Apache 2.0 license",
    "DLSS 4 runs on RTX 40-series GPUs",
]


def test_tokenize_keeps_version_numbers_whole():
    assert tokenize("Gemini 2.5, Flash!") == ["gemini", "2.5", "flash"]


def test_bm25_puts_the_exact_match_first():
    assert bm25_rank("Which license does Granite use?", DOCS)[0] == 1


def test_bm25_leaves_out_documents_that_do_not_match():
    assert bm25_rank("DLSS", DOCS) == [2]
    assert bm25_rank("unrelated", DOCS) == []
    assert bm25_rank("anything", []) == []


def test_fusion_rewards_agreement_between_rankings():
    assert reciprocal_rank_fusion([[0, 1, 2], [1, 3]])[0] == 1


def test_fusion_keeps_items_found_by_one_ranking():
    assert set(reciprocal_rank_fusion([[0], [5]])) == {0, 5}
