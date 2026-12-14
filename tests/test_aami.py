import numpy as np

from src.data.aami import AAMI_CLASSES, CLASS_TO_INDEX, is_beat, map_annotations, to_aami


def test_mapping_matches_ec57():
    expected = {
        "N": "NLRej", "S": "AaJS", "V": "VE", "F": "F", "Q": "/fQ",
    }
    for cls, symbols in expected.items():
        for s in symbols:
            assert to_aami(s) == cls, s


def test_non_beat_symbols_ignored():
    for s in ["+", "~", "|", "!", "[", "]", "x", '"', "p", "t"]:
        assert not is_beat(s)


def test_map_annotations_filters_and_indexes():
    symbols = ["+", "N", "A", "~", "V", "F", "/", "x", "L"]
    samples = list(range(len(symbols)))
    idx, y = map_annotations(symbols, samples)
    np.testing.assert_array_equal(idx, [1, 2, 4, 5, 6, 8])
    np.testing.assert_array_equal(y, [CLASS_TO_INDEX[c] for c in "NSVFQN"])
    assert AAMI_CLASSES == ("N", "S", "V", "F", "Q")
