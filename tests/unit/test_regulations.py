"""The regulation registry: parsing, rendering and the checks that guard citations."""

import pytest

from duco.compliance import regulations as regs


def test_registry_parses_every_entry_with_its_source():
    entries = regs.registry().entries
    assert set(entries) == {
        "HI-18a",
        "HI-15b",
        "HI-16a",
        "HI-16b",
        "HI-17c",
        "PPI-B-docs",
        "PPI-B-15days",
        "PR-2024-9-1-d",
        "NAIC-6D1",
    }
    for entry in entries.values():
        # Only the US comparator entry comes from outside IRDAI, and it says so.
        if entry.id.startswith("NAIC-"):
            assert entry.url.startswith("https://content.naic.org/")
            assert "not Indian law" in entry.topic
        else:
            assert entry.text and entry.url.startswith("https://irdai.gov.in/")
        assert entry.kind in {"quote", "paraphrase"}
    assert entries["HI-15b"].text == "immediately but not more than one hour"


def test_quotes_render_quoted_with_citation_and_paraphrases_without():
    assert regs.cite("HI-16a") == (
        "“within three hours” (IRDAI Master Circular on Health Insurance Business, "
        "29.05.2024, Ch. I ¶16(a))"
    )
    assert not regs.cite("PPI-B-15days").startswith("“")
    with pytest.raises(KeyError, match="no regulation"):
        regs.cite("HI-99")


def test_repealed_rules_are_caught_except_in_the_repeal_statement():
    assert regs.forbidden_citations(regs.cite("PR-2024-9-1-d")) == []
    bad = "Settled under IRDAI/HLT/REG/CIR/193/07/2020 and the Health Insurance) Regulations 2016."
    assert len(regs.forbidden_citations(bad)) == 2


def test_unrecorded_quotes_next_to_a_regulator_are_caught():
    text = f"Due {regs.cite('HI-15b')}; also “within 30 minutes” (IRDAI Master Circular, ¶15)."
    assert regs.uncited_quotes(text) == ["within 30 minutes"]
    assert regs.cited_ids(text) == ["HI-15b"]
    assert regs.uncited_quotes("the patient said “it hurts” (clinical history)") == []


def test_malformed_entries_are_rejected():
    with pytest.raises(ValueError, match="malformed"):
        regs.parse("## X-1\n- **Topic:** t\n- **Kind:** quote\n\n> text\n")
