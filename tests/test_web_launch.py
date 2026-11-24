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
