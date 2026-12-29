import socket

from streamlit.testing.v1 import AppTest

pytest_plugins = ("tests.stored_fixtures",)


def test_stored_opportunities_embedded_review_is_offline(tmp_path, monkeypatch, demo_root):
    monkeypatch.setenv("EQUALIZER_DATA_MODE", "stored")
    monkeypatch.setenv("EQUALIZER_DATASET_DIR", demo_root)
    monkeypatch.setenv("EQUALIZER_WORKSPACE_ROOT", str(tmp_path / "workspaces"))

    def no_network(*args, **kwargs):
        raise AssertionError("stored recommendation review attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    app = AppTest.from_file("streamlit_app.py", default_timeout=180).run()
    assert not app.exception
    app.button(key="daily_refresh").click().run()
    assert not app.exception
    assert not app.button(key="daily_open_rec").disabled
    app.button(key="daily_open_rec").click().run()
    assert not app.exception
    app.toggle(key="daily_full_package").set_value(True).run()
    assert not app.exception
    assert any("Full recommendation package" in header.value for header in app.header)
