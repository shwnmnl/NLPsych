from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from nlpsych.project import TextLanguage
from nlpsych_web.api import create_app
from nlpsych_web.service import WebProjectService


def moderate_frame(rows: int = 360) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "response_id": [f"R{index:04d}" for index in range(rows)],
            "participant_id": [f"P{index // 3:03d}" for index in range(rows)],
            "group": ["control" if index % 2 == 0 else "intervention" for index in range(rows)],
            "visit": [f"T{index % 3 + 1}" for index in range(rows)],
            "eligible": [index % 5 != 0 for index in range(rows)],
            "narrative": [
                f"Participant narrative number {index} contains enough words for review."
                for index in range(rows)
            ],
            "score": list(range(rows)),
        }
    )


def service_with_moderate_data() -> WebProjectService:
    service = WebProjectService()
    frame = moderate_frame()
    service.create_from_dataset(frame.to_csv(index=False).encode(), "moderate.csv")
    project = service.active_project
    assert project is not None
    project.set_role("participant_id", "identifier")
    project.set_role("group", "group")
    project.set_role("visit", "categorical")
    project.set_role("eligible", "categorical")
    return service


def test_complete_bounded_observation_access_filters_and_sorts_before_paging():
    service = service_with_moderate_data()
    first = service.observations(limit=100)
    third = service.observations(offset=200, limit=100)
    assert first.total == third.total == 360
    assert len(first.observations) == len(third.observations) == 100
    assert not ({item.id for item in first.observations} & {item.id for item in third.observations})
    project = service.active_project
    assert project is not None
    assert set(first.observations[0].metadata) == set(project.frame.columns) - set(
        project.text_columns
    )
    assert set(first.observations[0].texts) == set(project.text_columns)

    scoped = service.observations(
        offset=0,
        limit=25,
        search="participant narrative",
        sort_by="score",
        sort_direction="desc",
        selected_field="score",
        filters={"group": ("group", "intervention"), "time": ("visit", "T2")},
    )
    expected = (
        moderate_frame()
        .query("group == 'intervention' and visit == 'T2'")
        .sort_values("score", ascending=False)
    )
    assert scoped.filtered_total == len(expected)
    assert scoped.distinct_participants == expected["participant_id"].nunique()
    assert [item.metadata["score"] for item in scoped.observations] == expected["score"].head(
        25
    ).tolist()
    assert len({item.id for item in scoped.observations}) == len(scoped.observations)


def test_review_checkpoint_roundtrips_and_reopens_after_metadata_change():
    service = service_with_moderate_data()
    before = service.dataset_review()
    assert before.review_status == "open"
    service.finish_dataset_review(expected_revision=before.revision)
    finished = service.dataset_review()
    assert finished.review_status == "complete"
    assert finished.review_completed_at

    _, payload = service.export_archive()
    reopened = WebProjectService()
    reopened.open_archive(payload)
    assert reopened.dataset_review().review_status == "complete"
    project = reopened.active_project
    assert project is not None
    reopened.set_role("score", "outcome", expected_revision=project.revision)
    assert reopened.dataset_review().review_status == "open"


def test_repeated_participant_ids_do_not_replace_stable_row_identity():
    service = service_with_moderate_data()
    page = service.observations(limit=200)
    assert page.distinct_participants == 120
    assert len({item.id for item in page.observations}) == 200
    participants = [item.metadata["participant_id"] for item in page.observations]
    assert len(set(participants)) < len(participants)


def test_working_data_api_exposes_scoped_pages_and_review_checkpoint():
    service = service_with_moderate_data()
    client = TestClient(create_app(service=service))
    response = client.get(
        "/api/v1/observations",
        params={
            "offset": 100,
            "limit": 100,
            "group_column": "group",
            "group_value": "control",
            "sort_by": "score",
            "sort_direction": "desc",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 360
    assert payload["filtered_total"] == 180
    assert payload["distinct_participants"] == 120
    assert payload["observations"][0]["metadata"]["score"] == 158

    review = client.get("/api/v1/data/review").json()
    finished = client.post(
        "/api/v1/data/review/finish", json={"expected_revision": review["revision"]}
    )
    assert finished.status_code == 200
    assert client.get("/api/v1/data/review").json()["review_status"] == "complete"


def test_review_explains_every_automatic_text_descriptive_and_no_source_columns():
    service = service_with_moderate_data()
    project = service.active_project
    assert project is not None
    review = service.dataset_review()
    records = {item["variable"]: item for item in review.derived_descriptives}
    expected = {
        name
        for name, variable in project.derived_variables.items()
        if variable.kind in {"linguistic", "text_count"}
    }
    assert set(records) == expected
    assert not set(project.dataset.columns) & set(records)
    assert all(
        item["full_name"] and len(item["explanation"].split()) >= 8 for item in records.values()
    )
    assert all("Derived variable" not in item["explanation"] for item in records.values())
    assert "natural logarithm" in records["narrative__log_word_count"]["explanation"].lower()
    assert records["narrative__word_count"]["source"] == "narrative"


def test_language_findings_follow_current_assignment_instead_of_stale_upload_audit():
    service = service_with_moderate_data()
    project = service.active_project
    assert project is not None
    assert any(item.code == "language_unknown" for item in project.audit.diagnostics)

    project.set_text_language(
        "narrative",
        TextLanguage(
            language="English",
            model="",
            confirmed=True,
            suggested_language="English",
            confidence=0.99,
        ),
    )
    confirmed = service.dataset_review()
    assert (
        confirmed.columns[[item["name"] for item in confirmed.columns].index("narrative")][
            "language"
        ]
        == "English"
    )
    assert not any(item["code"] == "language_unknown" for item in confirmed.diagnostics)

    project.set_text_language(
        "narrative",
        TextLanguage(
            language="xx",
            model="",
            confirmed=False,
            suggested_language="English",
            confidence=0.72,
        ),
    )
    suggested = service.dataset_review()
    finding = next(item for item in suggested.diagnostics if item["code"] == "language_unknown")
    assert "detected suggestion English" in finding["message"]

    project.set_role("narrative", "categorical")
    assert not any(
        item["code"] == "language_unknown" for item in service.dataset_review().diagnostics
    )
