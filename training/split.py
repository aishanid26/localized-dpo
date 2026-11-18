# split a (correct, incorr) pair of token id lists into prefix/middle/suffix

PREFIX, MIDDLE, SUFFIX = 0, 1, 2

def common_prefix_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i

def common_suffix_len(a, b, prefix_len):
    n = min(len(a), len(b)) - prefix_len
    j = 0
    while j < n and a[-1 - j] == b[-1 - j]:
        j += 1
    return j

# returns (prefix_len, suffix_len) which are = for both seq
def split_pair(chosen_ids, rejected_ids):
    p = common_prefix_len(chosen_ids, rejected_ids)
    s = common_suffix_len(chosen_ids, rejected_ids, p)
    return p, s

# labels each token as PREFIX, MIDDLE or SUFFIX
def region_labels(length, prefix_len, suffix_len):
    return [PREFIX] * prefix_len + [MIDDLE] * (length - prefix_len - suffix_len) + [SUFFIX] * suffix_len