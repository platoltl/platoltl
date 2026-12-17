"""The mp4 encoder sizes its raw frames from `renderer.screen_size`, so a renderer that
resizes its window must keep that attribute equal to the actual surface. FalloutWorld
snaps the window down to a whole number of grid cells."""

from test.conftest import make_shipped_env


def test_declared_screen_size_matches_the_surface(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    env, params = make_shipped_env("FalloutWorld")
    renderer = env.get_renderer(params)
    try:
        assert renderer._screen.get_size() == (
            renderer.screen_size,
            renderer.screen_size,
        )
    finally:
        renderer.close()
