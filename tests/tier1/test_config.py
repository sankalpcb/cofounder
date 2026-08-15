import pytest

from founder.config import ConfigError, Settings, load_settings

pytestmark = pytest.mark.tier1


def an_env(**overrides: str) -> dict[str, str]:
    env = {
        "TAVILY_API_KEY": "tvly-test",
        "DATABASE_URL": "postgresql://founder:founder@localhost:5433/founder",
        "LLAMA_API_KEY": "llama-test",
    }
    env.update(overrides)
    return env


def test_settings_are_read_from_the_supplied_environment():
    settings = load_settings(an_env())

    assert settings.tavily_api_key == "tvly-test"
    assert settings.database_url.endswith("/founder")


def test_a_missing_required_variable_names_itself_in_the_error():
    # A run that dies three calls deep with a 401 costs more to diagnose than
    # one that refuses at startup saying which variable is absent.
    env = an_env()
    del env["TAVILY_API_KEY"]

    with pytest.raises(ConfigError, match="TAVILY_API_KEY"):
        load_settings(env)


def test_a_blank_required_variable_is_treated_as_missing():
    with pytest.raises(ConfigError, match="DATABASE_URL"):
        load_settings(an_env(DATABASE_URL="   "))


def test_every_missing_variable_is_reported_at_once():
    # Fixing one variable per failed run is a slow way to learn what is needed.
    with pytest.raises(ConfigError) as excinfo:
        load_settings({})

    message = str(excinfo.value)
    assert "TAVILY_API_KEY" in message
    assert "DATABASE_URL" in message


def test_the_model_provider_key_is_optional_so_offline_work_still_loads():
    # Tiers 1-3 never call a model. Requiring the key would block the tests
    # that run on every commit.
    settings = load_settings({k: v for k, v in an_env().items() if k != "LLAMA_API_KEY"})

    assert settings.llama_api_key is None


def test_settings_are_immutable():
    settings = load_settings(an_env())

    with pytest.raises(Exception):
        settings.tavily_api_key = "changed"  # type: ignore[misc]


def test_settings_do_not_leak_secrets_when_printed():
    # Settings land in tracebacks and debug logs; the keys must not ride along.
    rendered = repr(load_settings(an_env()))

    assert "tvly-test" not in rendered
    assert "llama-test" not in rendered


def test_settings_construct_directly_for_tests_without_an_environment():
    settings = Settings(tavily_api_key="k", database_url="postgresql:///x")

    assert settings.llama_api_key is None
