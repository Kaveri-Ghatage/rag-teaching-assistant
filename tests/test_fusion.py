import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from fusion import reciprocal_rank_fusion


def test_chunk_in_both_lists_ranks_first():
    dense = [1, 2, 3]
    sparse = [2, 4, 1]
    assert reciprocal_rank_fusion(dense, sparse)[0] == 2


def test_empty_lists_give_empty_result():
    assert reciprocal_rank_fusion([], []) == []


def test_every_chunk_appears_once():
    out = reciprocal_rank_fusion([1, 2], [2, 3])
    assert sorted(out) == [1, 2, 3]


@pytest.mark.parametrize("k", [10, 60, 100])
def test_works_for_different_k(k):
    out = reciprocal_rank_fusion([1, 2, 3], [3, 2, 1], k=k)
    assert sorted(out) == [1, 2, 3]


def test_top_of_both_lists_wins_over_one_list_only():
    out = reciprocal_rank_fusion([7, 8, 9], [7, 10, 11])
    assert out[0] == 7