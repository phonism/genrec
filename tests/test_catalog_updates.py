"""Regression tests for collision resolution, live updates and retained beam scores."""

import pytest

from genrec.modules.metrics import SemanticIdItemMapper

SIDS = [[0, 1], [0, 1], [1, 0]]


def test_promotion_uses_original_popularity_and_tie_breaks():
    mapper = SemanticIdItemMapper(SIDS, [100, 50, 3])
    mapper.register_item(9, [0, 1], popularity=1)
    assert mapper.sid_to_item[(0, 1)] == 0
    assert mapper.num_items == 4 and mapper.max_collision_group == 3
    assert mapper.remove_item(0)
    assert mapper.sid_to_item[(0, 1)] == 1
    mapper.register_item(9, [0, 1], popularity=50)
    assert mapper.sid_to_item[(0, 1)] == 1
    mapper.register_item(9, [1, 1], popularity=99)
    assert mapper.max_collision_group == 1
    assert mapper.num_collision_items == 0
    assert mapper.collision_rate == 0
    assert mapper.remove_item(9)
    assert not mapper.remove_item(9)
    assert (1, 1) not in mapper.sid_to_item


def test_source_indices_survive_invalid_and_duplicate_candidates():
    mapper = SemanticIdItemMapper(SIDS, [100, 50, 3])
    row = [[9, 9], [0, 1], [0, 1], [1, 0]]
    assert mapper.resolve_candidates(row, 3) == ([0, 2, -1], [1, 3, -1])
    assert mapper.resolve_candidates(row, 2, deduplicate=False) == ([0, 0], [1, 2])


def _pipeline(sids=SIDS, popularity=(100, 50, 3), model=None):
    pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from genrec.core.decoding import CatalogTrie
    from genrec.core.pipeline import GenerativeRecPipeline
    from tests.test_lcrec_constrained_beam import decoding_tables, make_model
    from tests.test_onerec_prefix import FakeTokenizer

    class Codes:
        num_layers = 2

        def encode(self, embedding):
            return np.atleast_2d(embedding).astype(np.int64)

    trie = CatalogTrie.from_semantic_ids(sids, 2, 4, FakeTokenizer())
    mapper = SemanticIdItemMapper(sids, popularity)
    return GenerativeRecPipeline(model or make_model(), Codes(), trie, mapper, *decoding_tables())


def test_pipeline_removal_replacement_and_rollback():
    pipeline = _pipeline()
    pipeline.register_item(9, [0, 1], popularity=1)
    assert pipeline.item_mapper.sid_to_item[(0, 1)] == 0
    assert pipeline.trie.semantic_id_count([0, 1]) == 3
    pipeline.register_item(9, [0, 1], popularity=2)
    assert pipeline.trie.semantic_id_count([0, 1]) == 3
    for invalid in ([0, 5], [0, 1, 2]):
        with pytest.raises(ValueError):
            pipeline.register_item(0, invalid)
        assert pipeline.item_mapper.sid_to_item[(0, 1)] == 0
        assert pipeline.trie.semantic_id_count([0, 1]) == 3
    assert pipeline.remove_item(9)
    assert pipeline.remove_item(0)
    assert pipeline.item_mapper.sid_to_item[(0, 1)] == 1
    assert pipeline.trie.semantic_id_count([0, 1]) == 1
    pipeline.register_item(1, [3, 3], popularity=0)
    assert not pipeline.trie.semantic_id_count([0, 1])
    assert (0, 1) not in pipeline.item_mapper.sid_to_item
    assert pipeline.trie.semantic_id_count([3, 3]) == 1


def test_pipeline_aligns_scores_after_deduplication():
    torch = pytest.importorskip("torch")

    class Model:
        def generate_constrained_beam(self, **kwargs):
            return (
                torch.tensor([[[0, 1], [0, 1], [3, 3], [1, 0]]]),
                torch.tensor([[-0.1, -0.5, -0.8, -0.9]]),
            )

    pipeline = _pipeline(model=Model())
    x = torch.ones((1, 2), dtype=torch.long)
    result = pipeline.recommend(x, x, topk=3, beam_width=4)
    assert result.item_ids.tolist() == [[0, 2, -1]]
    torch.testing.assert_close(result.scores, torch.tensor([[-0.1, -0.9, float("-inf")]]))


def test_one_prefix_can_expand_to_multiple_items_with_wide_beam():
    torch = pytest.importorskip("torch")
    pipeline = _pipeline([[0, 0], [0, 3]], [1, 2])
    x = torch.ones((1, 2), dtype=torch.long)
    result = pipeline.recommend(x, x, topk=4)
    assert result.item_ids.tolist() == [[1, 0, -1, -1]]
    assert torch.isfinite(result.scores[0, :2]).all()
    assert torch.isneginf(result.scores[0, 2:]).all()
    for item_id in [0, 1]:
        assert pipeline.remove_item(item_id)
    empty = pipeline.recommend(x, x, topk=2)
    assert empty.item_ids.tolist() == [[-1, -1]]
    assert torch.isneginf(empty.scores).all()
