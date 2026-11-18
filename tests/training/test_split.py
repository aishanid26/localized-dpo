import pytest
from training.split import MIDDLE, PREFIX, SUFFIX, region_labels, split_pair

@pytest.mark.parametrize("chosen, rejected, expected", [
    ([1, 2, 3, 4, 5, 9, 9], [1, 2, 3, 7, 9, 9], (3, 2)), 
    ([1, 2, 3], [1, 2, 3], (3, 0)),                     
    ([1, 2], [1, 2, 3], (2, 0)),                        
    ([1, 2, 1], [1, 1], (1, 1)),                       
    ([5], [6], (0, 0)),                               
    ([], [4], (0, 0)),                                  
])

def test_split_pair(chosen, rejected, expected):
    assert split_pair(chosen, rejected) == expected

def test_regions_cover_every_token_once():
    chosen, rejected = [1, 2, 3, 4, 5, 9, 9], [1, 2, 3, 7, 9, 9]
    p, s = split_pair(chosen, rejected)
    assert region_labels(len(chosen), p, s) == [PREFIX] * 3 + [MIDDLE] * 2 + [SUFFIX] * 2
    assert region_labels(len(rejected), p, s) == [PREFIX] * 3 + [MIDDLE] * 1 + [SUFFIX] * 2

def test_identical_sequences_have_no_middle_or_suffix():
    p, s = split_pair([1, 2, 3], [1, 2, 3])
    assert region_labels(3, p, s) == [PREFIX] * 3
