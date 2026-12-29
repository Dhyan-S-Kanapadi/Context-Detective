import json

import pytest

from app.verification_benchmark import LABELS, sample_records
from app.verification_eval import validate_dataset


def source_rows():
    return [
        {"unique_id": f"{label}-{idx}", "revision_type": "real", "label": label,
         "claim": f"claim {label} {idx}", "evidence": f"evidence {label} {idx}",
         "page": f"page {label} {idx}"}
        for label in LABELS for idx in range(5)
    ]


def test_deterministic_balanced_sample_and_no_duplicate_pages():
    rows = source_rows()
    rows += [
        {"unique_id": "synthetic", "revision_type": "synthetic", "label": "SUPPORTS"},
        {"unique_id": "oversized", "revision_type": "real", "label": "SUPPORTS",
         "claim": "claim", "page": "page", "evidence": "x" * 601},
        {"unique_id": "same-page", "revision_type": "real", "label": "SUPPORTS",
         "claim": "different claim", "page": "page REFUTES 1", "evidence": "different excerpt"},
    ]
    data, stats = sample_records(rows, 3)
    assert sample_records(reversed(rows), 3) == (data, stats)
    dataset = validate_dataset(json.dumps(data).encode())
    assert len(dataset.cases) == 9
    assert len({case.group_id for case in dataset.cases}) == 9
    assert all(sum(case.expected == value for case in dataset.cases) == 3 for value in LABELS.values())
    assert stats["excluded"] == {"non_real_revision": 1, "over_budget_record": 1}


def test_sample_requires_enough_eligible_pages():
    with pytest.raises(ValueError, match="not enough"):
        sample_records(source_rows(), 10)


def test_duplicate_source_id_rejected():
    rows = source_rows()
    rows.append(rows[0])
    with pytest.raises(ValueError, match="duplicate"):
        sample_records(rows, 2)
