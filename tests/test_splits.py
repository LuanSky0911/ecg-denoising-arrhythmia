import pandas as pd
import pytest

from src.data.splits import (
    ALL_MITDB_RECORDS, Splits, count_beats, load_splits, select_validation_records, validate_splits,
)


def test_record_universe():
    assert len(ALL_MITDB_RECORDS) == 48 == len(set(ALL_MITDB_RECORDS))


def test_splits_inter_patient():
    s = load_splits()
    assert len(s.ds1) == 22 and len(s.ds2) == 22
    assert not set(s.ds1) & set(s.ds2)
    for paced in (102, 104, 107, 217):
        assert paced not in s.ds1 and paced not in s.ds2
    assert len(s.paper_records) == 15
    assert len(s.dataset3_train) == 44
    assert not set(s.dataset3_train) & set(s.dataset3_test)


def test_val_is_subset_of_ds1_and_disjoint_from_train():
    s = load_splits()
    if s.ds1_val is None:
        pytest.skip("DS1_val chưa chọn")
    assert len(s.ds1_val) == 4
    assert set(s.ds1_val) <= set(s.ds1)
    assert not set(s.ds1_val) & set(s.ds1_train)
    assert not (set(s.ds1_val) | set(s.ds1_train)) & set(s.ds2)


def test_validate_rejects_overlap():
    s = load_splits()
    bad = Splits(s.paper_records, s.dataset3_test, s.paced, s.ds1, s.ds2 + [s.ds1[0]], None)
    with pytest.raises(ValueError):
        validate_splits(bad)


def test_select_validation_respects_constraints():
    counts = pd.DataFrame(
        {"N": [1000] * 8, "S": [0, 50, 10, 300, 20, 5, 15, 0],
         "V": [100, 0, 20, 10, 30, 40, 5, 300], "F": [0] * 8, "Q": [0] * 8},
        index=list(range(8)),
    )
    val = select_validation_records(counts, n_val=2, max_beat_frac=0.3)
    sub, tot = counts.loc[val].sum(), counts.sum()
    assert 0.1 <= sub["S"] / tot["S"] <= 0.35
    assert 0.1 <= sub["V"] / tot["V"] <= 0.35
    assert select_validation_records(counts, n_val=2, max_beat_frac=0.3) == val  # tất định


@pytest.mark.data
def test_ds2_counts_match_literature(raw_dirs):
    """Số nhịp DS2 theo de Chazal (2004): N 44259, S 1837, V 3221, F 388, Q 7."""
    c = count_beats(load_splits().ds2, raw_dirs["mitdb"]).sum()
    assert dict(c) == {"N": 44259, "S": 1837, "V": 3221, "F": 388, "Q": 7}
