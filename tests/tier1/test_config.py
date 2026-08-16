import pytest

from founder.config import ConfigError, Settings, load_settings

pytestmark = pytest.mark.tier1


def an_env(**overrides: str) -> dict[str, str]:
    env = {
        "TAVILY_API_KEY": "tvly-test",
        "DATABASE_URL": "postgresql://founder:founder@localhost:5434/founder",
        "META_API_KEY": "meta-test",
    }
    env.update(overrides)
    return env


def test_settings_are_read_from_the_supplied_environment():
    settings = load_settings(an_env())

    assert settings.tavily_api_key == "tvly-test"
    assert settings.database_url.endswith("/founder")


def test_a_missing_database_url_names_itself_in_the_error():
    # A run that dies three calls deep costs more to diagnose than one that
    # refuses at startup saying which variable is absent.
    env = an_env()
    del env["DATABASE_URL"]

    with pytest.raises(ConfigError, match="DATABASE_URL"):
        load_settings(env)


def test_a_key_a_command_needs_is_named_by_that_command():
    # Listing a stored profile needs no search key. Requiring one to load
    # would be a demand the work does not justify, so the requirement belongs
    # to the command rather than to loading.
    settings = load_settings({k: v for k, v in an_env().items() if k != "TAVILY_API_KEY"})

    with pytest.raises(ConfigError, match="TAVILY_API_KEY"):
        settings.require("TAVILY_API_KEY")


def test_requiring_a_key_that_is_present_passes_quietly():
    load_settings(an_env()).require("TAVILY_API_KEY", "META_API_KEY")


def test_a_blank_required_variable_is_treated_as_missing():
    with pytest.raises(ConfigError, match="DATABASE_URL"):
        load_settings(an_env(DATABASE_URL="   "))


def test_every_missing_variable_is_reported_at_once():
    # Fixing one variable per failed run is a slow way to learn what is needed.
    settings = load_settings(an_env(TAVILY_API_KEY="", META_API_KEY=""))

    with pytest.raises(ConfigError) as excinfo:
        settings.require("TAVILY_API_KEY", "META_API_KEY")

    message = str(excinfo.value)
    assert "TAVILY_API_KEY" in message
    assert "META_API_KEY" in message


def test_the_model_provider_key_is_optional_so_offline_work_still_loads():
    # Tiers 1-3 never call a model. Requiring the key would block the tests
    # that run on every commit.
    settings = load_settings({k: v for k, v in an_env().items() if k != "META_API_KEY"})

    assert settings.meta_api_key is None


def test_settings_are_immutable():
    settings = load_settings(an_env())

    with pytest.raises(Exception):
        settings.tavily_api_key = "changed"  # type: ignore[misc]


def test_settings_do_not_leak_secrets_when_printed():
    # Settings land in tracebacks and debug logs; the keys must not ride along.
    rendered = repr(load_settings(an_env()))

    assert "tvly-test" not in rendered
    assert "meta-test" not in rendered


def test_settings_construct_directly_for_tests_without_an_environment():
    settings = Settings(database_url="postgresql:///x", tavily_api_key="k")

    assert settings.meta_api_key is None


# -- tracing, which is optional by design -------------------------------------


def test_langfuse_keys_are_read_when_present():
    settings = load_settings(
        an_env(
            LANGFUSE_PUBLIC_KEY="pk-lf-1",
            LANGFUSE_SECRET_KEY="sk-lf-1",
            LANGFUSE_HOST="http://localhost:3000",
        )
    )

    assert settings.langfuse_public_key == "pk-lf-1"
    assert settings.langfuse_secret_key == "sk-lf-1"
    assert settings.langfuse_host == "http://localhost:3000"


def test_settings_load_with_no_tracing_configured():
    # Absent tracing is a valid state, not a misconfiguration. A command that
    # refused to research an idea because the trace server was not set up
    # would be making a demand the work does not justify.
    settings = load_settings(an_env())

    assert settings.langfuse_public_key is None


def test_the_langfuse_secret_stays_out_of_the_repr():
    # Settings appear in tracebacks. A key that rides along there has
    # effectively been published.
    settings = load_settings(an_env(LANGFUSE_SECRET_KEY="sk-lf-secret"))

    assert "sk-lf-secret" not in repr(settings)
