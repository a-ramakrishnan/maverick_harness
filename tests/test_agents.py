import pytest

from maverick_harness.agents.catalog import (
    BUILTIN_AGENTS,
    AgentSpec,
    format_subagent_catalog,
    get_agent_spec,
)


def test_builtin_agents_roles_and_recursion_safety() -> None:
    assert set(BUILTIN_AGENTS) == {"build", "plan", "explore", "reviewer"}

    build = get_agent_spec("build")
    assert build.can_delegate is True
    assert build.read_only is False

    for name in ("plan", "explore", "reviewer"):
        spec = get_agent_spec(name)
        assert spec.can_delegate is False
        assert spec.read_only is True


def test_unknown_agent_raises_helpful_error() -> None:
    with pytest.raises(ValueError, match="Unknown agent 'ghost'"):
        get_agent_spec("ghost")


def test_format_subagent_catalog_excludes_parent() -> None:
    text = format_subagent_catalog(exclude={"build"})
    assert "`build`" not in text
    assert "`explore`" in text
    assert "`plan`" in text
    assert "`reviewer`" in text


def test_custom_domain_catalog_works_seamlessly() -> None:
    fin_catalog = {
        "researcher": AgentSpec(
            name="researcher",
            description="Reads filings and extracts key metrics.",
            role_instructions="Extract exact numbers with citations.",
            read_only=True,
            max_steps=10,
        ),
    }
    spec = get_agent_spec("researcher", catalog=fin_catalog)
    assert spec.name == "researcher"
    assert "`researcher`" in format_subagent_catalog(catalog=fin_catalog)
