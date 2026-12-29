import pytest

from recovery_drill import require_disposable_pair


SOURCE = "postgresql+psycopg://tester:synthetic@127.0.0.1:45454/context_recovery_source"
TARGET = "postgresql+psycopg://tester:synthetic@127.0.0.1:45454/context_recovery_restored"


def test_recovery_pair_requires_distinct_disposable_databases():
    first, second = require_disposable_pair(SOURCE, TARGET, True)
    assert first.database != second.database


@pytest.mark.parametrize("source,target,confirm", [
    (SOURCE, TARGET, False),
    (SOURCE, SOURCE, True),
    (SOURCE.replace("127.0.0.1", "db.example.invalid"), TARGET, True),
    (SOURCE, TARGET.replace(":45454", ":45455"), True),
    (SOURCE, TARGET.replace("context_recovery_restored", "production"), True),
    (SOURCE, TARGET.replace(":synthetic@", ":other@"), True),
    (SOURCE + "?host=other", TARGET, True),
    (SOURCE.replace(":45454", ""), TARGET, True),
])
def test_recovery_pair_rejects_unsafe_destination(source, target, confirm):
    with pytest.raises(ValueError, match="disposable loopback"):
        require_disposable_pair(source, target, confirm)
