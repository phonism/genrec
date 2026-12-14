import json

import pytest

from scripts.check_prompt_replay import audit, replay


def test_assignment_replay_is_reproducible_and_aggregate_only(tmp_path):
    for split in ("Beauty", "Sports", "Toys"):
        path = tmp_path / split / "user_sequence.txt"
        path.parent.mkdir()
        path.write_text("".join(f"private-user-{i} 0 1 2 3 4\n" for i in range(100)))
    result = audit(tmp_path)
    assert "private-user" not in json.dumps(result)
    assert len(result["rows"]) == 12
    assert result == audit(tmp_path)
    for row in result["rows"]:
        assert row["replay_changes"] == 0
        assert row["iid_control_changes"] > 0
        assert sum(row["template_counts"]) == row["n"] == 100


@pytest.mark.parametrize("bad_users", [[], ["repeated", "repeated"]])
def test_duplicate_user_rows_are_rejected(bad_users):
    with pytest.raises(ValueError, match="distinct"):
        replay(bad_users, "beauty", "test", 5)
