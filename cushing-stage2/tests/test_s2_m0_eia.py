import hashlib
import json
from datetime import date
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from cushing_stage2 import eia_client as eia
from cushing_stage2.progress import finish_run, load_progress, render_bar


def observation(period, value):
    return {"period": period, "value": value}


def page(total, *rows):
    response = Mock()
    response.json.return_value = {"response": {"total": str(total), "data": list(rows)}}
    return response


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def unexpected_request(*args, **kwargs):
        pytest.fail("Tests must use mocked EIA responses.")

    monkeypatch.setattr(requests.Session, "request", unexpected_request)


@pytest.fixture
def project(tmp_path):
    manifest = load_progress(tmp_path)
    for key, milestone in manifest["milestones"].items():
        for task_id, task in milestone["tasks"].items():
            task["complete"] = key == "S2-M0" and not task_id.startswith("eia_")
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "stage2_progress.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def test_pagination_matches_query_and_uses_offsets(capsys):
    first = observation("2016-01-01", "40000")
    second = observation("2016-01-08", "41250")
    session = Mock()
    session.get.side_effect = [page(2, first), page(2, second)]

    rows, pages = eia.fetch_weekly(session, "fake-key")

    assert (rows, pages) == ([first, second], 2)
    first_request, second_request = session.get.call_args_list
    assert first_request.args == ("https://api.eia.gov/v2/petroleum/stoc/wstk/data/",)
    params = first_request.kwargs["params"]
    assert params == {
        "api_key": "fake-key",
        "frequency": "weekly",
        "data[0]": "value",
        "facets[series][]": "W_EPC0_SAX_YCUOK_MBBL",
        "start": "2016-01-01",
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": 5000,
        "offset": 0,
    }
    assert second_request.kwargs["params"] == {**params, "offset": 1}
    assert "2/2" in capsys.readouterr().err


def test_sort_deduplicate_convert_and_calculate_weekly_changes():
    frame, duplicates = eia.normalize_weekly([
        observation("2016-01-15", "40565"),
        observation("2016-01-08", "41250"),
        observation("2016-01-01", "40000"),
        observation("2016-01-22", "40565"),
        observation("2016-01-15", 40565),
    ])
    assert duplicates == 1
    assert str(frame[eia.WEEK].dtype) == "datetime64[ns]"
    assert frame[eia.WEEK].dt.strftime("%Y-%m-%d").tolist() == [
        "2016-01-01", "2016-01-08", "2016-01-15", "2016-01-22",
    ]
    assert frame["inventory_kbbl"].tolist() == [40000, 41250, 40565, 40565]
    assert frame["inventory_mmbbl"].tolist() == [40, 41.25, 40.565, 40.565]
    assert frame["wow_change_mmbbl"].iloc[1:].tolist() == pytest.approx([1.25, -0.685, 0.0])
    assert frame["wow_direction"].iloc[1:].tolist() == [1, -1, 0]
    assert frame.loc[0, ["wow_change_mmbbl", "wow_direction"]].isna().all()


@pytest.mark.parametrize(("rows", "message"), [
    ([observation("2016-01-02", 40000)], "2016-01-02 is not a Friday"),
    ([observation("2016-01-01", 40000), observation("2016-01-15", 40000)], "weekly gap.*14 days"),
    ([observation("2016-01-01", None)], "missing or nonnumeric"),
    ([observation("2016-01-01", 95001)], "outside"),
    ([observation("2016-01-01", 9999)], "outside"),
    ([observation("2016-01-01", 40000), observation("2016-01-01", 42000)], "conflicting duplicate"),
])
def test_weekly_qa_rejects_bad_data(rows, message):
    with pytest.raises(ValueError, match=message):
        eia.normalize_weekly(rows)


def test_progress_tracker_rendering_and_persistence(project, capsys):
    initial = "S2-M0 Setup & EIA Ground Truth [####--] 4/6 tasks (67%)"
    assert render_bar("S2-M0 Setup & EIA Ground Truth", 4, 6, "tasks", width=6) == initial
    finish_run(project, "S2-M0")
    assert capsys.readouterr().out.splitlines() == [
        initial, "Stage 2 Project [----------] 0/5 milestones (0%)",
    ]

    finish_run(project, "S2-M0", completed=("eia_validated", "eia_published"))
    finish_run(project, "S2-M0", completed=("eia_validated", "eia_published"))
    dashboard = (project / "reports/PROGRESS.md").read_text(encoding="utf-8")
    completed = [
        "S2-M0 Setup & EIA Ground Truth [######] 6/6 tasks (100%)",
        "Stage 2 Project [##--------] 1/5 milestones (20%)",
    ]
    assert capsys.readouterr().out.splitlines() == completed * 2
    assert all(bar in dashboard for bar in completed)
    assert "S2-M4 Forecast Publication" in dashboard


def test_missing_key_names_exact_env_path(project, capsys, monkeypatch):
    monkeypatch.delenv("EIA_API_KEY", raising=False)
    (project / ".env").write_text("EIA_API_KEY=\n", encoding="utf-8")
    assert eia.main([], root=project) == 1
    captured = capsys.readouterr()
    assert str(project / ".env") in captured.err
    assert "4/6 tasks" in captured.out
    assert not (project / "reports/s2_m0_eia_receipt.json").exists()


def test_cli_publishes_parquet_receipt_and_progress(project, capsys, monkeypatch):
    monkeypatch.delenv("EIA_API_KEY", raising=False)
    (project / ".env").write_text("EIA_API_KEY=offline-example\n", encoding="utf-8")
    response = page(2, observation("2016-01-01", "40000"), observation("2016-01-08", "39950"))
    get = Mock(return_value=response)
    monkeypatch.setattr(requests.Session, "get", get)

    assert eia.main(["--start-date", "2016-01-01", "--end-date", "2016-01-08"], root=project) == 0

    assert get.call_args.kwargs["params"]["end"] == date(2016, 1, 8).isoformat()
    assert get.call_args.kwargs["params"]["api_key"] == "offline-example"
    receipt_text = (project / "reports/s2_m0_eia_receipt.json").read_text(encoding="utf-8")
    receipt = json.loads(receipt_text)
    parquet = project / receipt["parquet"]
    assert receipt["rows"] == receipt["raw_rows"] == 2
    assert receipt["last_week"] == "2016-01-08"
    assert receipt["qa"] == "passed"
    assert "offline-example" not in receipt_text
    assert hashlib.sha256(parquet.read_bytes()).hexdigest() == receipt["parquet_sha256"]
    assert pd.read_parquet(parquet)["wow_direction"].iloc[1] == -1
    assert "1/5 milestones (20%)" in capsys.readouterr().out
