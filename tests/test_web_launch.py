import sys

import pytest

import nlpsych_web.launch as launch


class ImmediateTimer:
    def __init__(self, _seconds, callback, args=()):
        self.callback = callback
        self.args = args

    def start(self):
        self.callback(*self.args)


def test_web_launcher_defaults_to_loopback_and_opens_local_browser(monkeypatch):
    calls = []
    monkeypatch.setattr(launch, "Timer", ImmediateTimer)
    monkeypatch.setattr(launch.webbrowser, "open", lambda url: calls.append(("browser", url)))
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(sys, "argv", ["nlpsych-web"])
    launch.main()
    assert calls[0] == ("browser", "http://127.0.0.1:8766")
    assert calls[1] == (
        ("nlpsych_web.api:create_app",),
        {"factory": True, "host": "127.0.0.1", "port": 8766},
    )


def test_web_launcher_no_browser_and_rejects_remote_bind(monkeypatch):
    calls = []
    monkeypatch.setattr(launch.webbrowser, "open", lambda url: calls.append(url))
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(
        sys, "argv", ["nlpsych-web", "--host", "localhost", "--port", "9000", "--no-browser"]
    )
    launch.main()
    assert calls == [{"factory": True, "host": "localhost", "port": 9000}]
    monkeypatch.setattr(sys, "argv", ["nlpsych-web", "--host", "0.0.0.0"])
    with pytest.raises(SystemExit):
        launch.main()


def _launch_with(monkeypatch, *argv):
    """Run the launcher without a server or browser; return the service it would serve."""
    served = []
    monkeypatch.setattr("nlpsych_web.api.create_app", lambda service: served.append(service))
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["nlpsych-web", "--no-browser", *argv])
    launch.main()
    return served[0]


def test_open_starts_with_a_saved_project(monkeypatch):
    from nlpsych_web.demo import DEMO_PROJECT_FILE

    service = _launch_with(monkeypatch, "--open", str(DEMO_PROJECT_FILE))
    assert service.has_project
    assert service.active_project.analyses


def test_open_starts_a_new_project_from_a_dataset(monkeypatch, tmp_path):
    dataset = tmp_path / "pilot_study.csv"
    dataset.write_text("response,score\nI felt calm.,3\nI felt tense.,5\n")
    service = _launch_with(monkeypatch, "--open", str(dataset))
    assert service.active_project.name == "pilot study"
    assert list(service.active_project.frame.columns[:2]) == ["response", "score"]


@pytest.mark.parametrize(
    ("filename", "content"),
    [("notes.txt", "text"), ("missing.csv", None), ("empty.csv", "")],
    ids=["unsupported_type", "missing_file", "unreadable_dataset"],
)
def test_open_refuses_to_start_with_a_file_it_cannot_load(monkeypatch, tmp_path, filename, content):
    path = tmp_path / filename
    if content is not None:
        path.write_text(content)
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: pytest.fail("server started"))
    monkeypatch.setattr(sys, "argv", ["nlpsych-web", "--no-browser", "--open", str(path)])
    with pytest.raises(SystemExit) as raised:
        launch.main()
    assert raised.value.code == 2
