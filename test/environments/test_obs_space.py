from test.conftest import make_shipped_env


def _env(exteroception: str):
    env, _ = make_shipped_env("RGBZoneEnv", exteroception=exteroception)
    return env


def test_rgb_zone_env_lidar_obs_space():
    obs_space = _env("lidar").observation_space()
    assert obs_space.shape is not None


def test_rgb_zone_env_rgb_lidar_obs_space():
    obs_space = _env("rgb_lidar").observation_space()
    assert obs_space.shape is not None


def test_rgb_zone_env_privileged_obs_space():
    obs_space = _env("privileged").observation_space()
    assert obs_space.shape is not None
