import gzip

import pytest

from genrec.data.evaluation_protocol import select_protocol_sequences

USERS = {
    "u1": [(1, 10), (2, 11), (3, 12), (8, 13), (10, 14)],
    "u2": [(4, 20), (5, 21), (6, 22), (9, 23), (11, 24)],
}


def _items(sequence):
    return [item_id for _, item_id in sequence]


def test_review_reader_supports_json_and_legacy_dicts_only(tmp_path, caplog):
    from genrec.data.amazon_records import parse_gzip_json

    path = tmp_path / "meta.json.gz"
    with gzip.open(path, "wt") as stream:
        stream.write('{"asin": "first", "verified": true}\n')
        stream.write("{'asin': 'second', 'description': None}\n")
        stream.write("dict(asin='not-a-literal')\ninvalid\n[]\n")
    assert list(parse_gzip_json(path)) == [
        {"asin": "first", "verified": True},
        {"asin": "second", "description": None},
    ]
    assert "Skipped 3 malformed Amazon records" in caplog.text


def test_leave_one_out_keeps_sorted_sequences():
    selected, info = select_protocol_sequences(USERS, "train")
    assert info.protocol == "leave_one_out"
    assert _items(selected[0][1]) == [10, 11, 12, 13, 14]


def test_global_temporal_targets_are_after_global_cutoffs():
    train, train_info = select_protocol_sequences(
        USERS, "train", protocol="global_temporal", temporal_train_ratio=0.5,
        temporal_valid_ratio=0.2,
    )
    valid, valid_info = select_protocol_sequences(
        USERS, "valid", protocol="global_temporal", temporal_train_ratio=0.5,
        temporal_valid_ratio=0.2,
    )
    test, test_info = select_protocol_sequences(
        USERS, "test", protocol="global_temporal", temporal_train_ratio=0.5,
        temporal_valid_ratio=0.2,
    )

    assert train_info.train_cutoff == valid_info.train_cutoff == test_info.train_cutoff
    assert train_info.valid_cutoff == valid_info.valid_cutoff == test_info.valid_cutoff

    # Remove the two placeholders consumed by existing train builders.
    for _, sequence in train:
        assert all(ts <= train_info.train_cutoff for ts, _ in sequence[:-2])
    # Existing valid/test builders see the penultimate/final interaction as target.
    for _, sequence in valid:
        assert train_info.train_cutoff < sequence[-2][0] <= train_info.valid_cutoff
    for _, sequence in test:
        assert sequence[-1][0] > train_info.valid_cutoff


def test_invalid_temporal_ratios_are_rejected():
    with pytest.raises(ValueError):
        select_protocol_sequences(
            USERS, "train", protocol="global_temporal",
            temporal_train_ratio=0.9, temporal_valid_ratio=0.1,
        )


@pytest.mark.parametrize("protocol", ["leave_one_out", "global_temporal"])
def test_explicit_prefixes_and_legacy_sequences_agree_on_real_targets(protocol):
    from genrec.core.data import samples_for_split
    from genrec.data.evaluation_protocol import prepare_protocol_sequences
    from genrec.modules.metrics import SemanticIdItemMapper

    users = {
        "a": [(8, 3), (1, 0), (2, 1), (3, 2), (10, 4)],
        "b": [(4, 5), (5, 0), (6, 0), (7, 0), (9, 0)],
    }
    prepared = prepare_protocol_sequences(users, protocol, 5, 0.4, 0.3)
    for split, holdout in [("train", 2), ("valid", 1), ("test", 0)]:
        legacy, _ = prepared.legacy_split(split)
        expected = [(uid, events[:-holdout] if holdout else events) for uid, events in legacy]
        assert prepared.prefixes(split) == expected
        samples = samples_for_split(prepared, split)
        assert [(s.user_id, s.target, s.history) for s in samples] == [
            (user, events[-1][1], tuple(_items(events[:-1])))
            for user, events in expected if len(events) >= 2
        ]
    if protocol == "global_temporal":
        assert [uid for uid, _ in prepared.prefixes("train")] == ["a", "b"]
        assert [s.user_id for s in samples_for_split(prepared, "train")] == ["a"]
        # Item 5 occurs only in a singleton training prefix. It beats unseen
        # item 3 despite item 3 having a smaller ID and a future interaction.
        catalog = [[0], [1], [2], [3], [4], [3]]
        prefixes = [_items(events) for _, events in prepared.prefixes("train")]
        mapper = SemanticIdItemMapper.from_sequences(catalog, prefixes, train_holdout=0)
        assert mapper.sid_to_item[(3,)] == 5
        legacy, _ = prepared.legacy_split("train")
        reference = SemanticIdItemMapper.from_sequences(catalog, [_items(seq) for _, seq in legacy])
        assert mapper.sid_to_item == reference.sid_to_item
