from tests.test_navigation_redesign import app_env, refresh, start


def test_watchlist_review_guidance_distinguishes_missing_live_and_saved_captures(app_env):
    _, files, load, _, recommend = app_env
    files.clear()
    app = start()
    values = dict(app.session_state["eq_params"])
    values["portfolio.watchlist"] = ["AAA UW Equity"]
    app.session_state["eq_params"] = values
    app.run()
    assert not app.exception

    def notices():
        return [notice.value for notice in app.info]

    def assert_watchlist_guidance():
        assert any("Watchlist signals remain available" in text and "require portfolio holdings" in text
                   and "Select a portfolio" in text for text in notices())
        assert not any("Recommendation review is unavailable until" in text for text in notices())
        assert not any(toggle.key == "daily_full_package" for toggle in app.toggle)

    assert_watchlist_guidance()
    assert any("No watchlist signal capture" in text for text in notices())
    load.assert_not_called()
    recommend.assert_not_called()

    refresh(app)
    assert_watchlist_guidance()
    assert not app.session_state["daily_live"].empty
    assert not any("No watchlist signal capture" in text for text in notices())
    assert not any("last saved signal capture" in text for text in notices())
    load.assert_called_once()
    recommend.assert_not_called()

    app.session_state["eq_md"] = None
    app.run()
    assert not app.exception
    assert_watchlist_guidance()
    assert any("last saved signal capture" in text for text in notices())
    assert not any("No watchlist signal capture" in text for text in notices())
    load.assert_called_once()
    recommend.assert_not_called()
