"""Tests for the illustrated Sim2Real & Scope analysis module and GUI tab."""

from __future__ import annotations

import plotly.graph_objects as go
import pytest

from app_ui import sim2real
from app_ui.sim2real_data import ABLATION_ROWS


def test_ablation_data_has_all_37_conditions() -> None:
    assert len(ABLATION_ROWS) == 37
    assert any(row["condition"] == "baseline" for row in ABLATION_ROWS)
    assert all("label" in row and "what_it_tests" in row for row in ABLATION_ROWS)


def test_factor_guides_cover_all_nine_factors() -> None:
    assert len(sim2real.FACTOR_CHOICES) == 9
    for choice in sim2real.FACTOR_CHOICES:
        md = sim2real.render_factor_guide(choice)
        assert "## " in md
        assert "What happens" in md
        assert "Why MolDeTr" in md
        assert "How to mitigate" in md


def test_sensitivity_figure_builds_valid_plotly_figure() -> None:
    fig = sim2real.sensitivity_figure()
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1
    assert fig.layout.title.text
    assert "\u2014" not in fig.layout.title.text


@pytest.mark.parametrize("choice", sim2real.FACTOR_CHOICES)
def test_factor_illustration_builds_two_trace_comparison(choice: str) -> None:
    fig = sim2real.factor_illustration_figure(choice)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 2
    assert fig.layout.title.text
    assert "\u2014" not in fig.layout.title.text
    for ann in fig.layout.annotations or ():
        assert "\u2014" not in (ann.text or "")


def test_brand_v3_colors_used_in_sim2real() -> None:
    assert sim2real.BRICK == "#9b3128"
    assert sim2real.BLUE == "#2566b0"
    assert sim2real.ORANGE == "#e08a1f"
    assert sim2real.TEAL == "#1f9e8c"


def test_filter_ablation_table_filters_by_family() -> None:
    all_rows = sim2real.filter_ablation_table("All")
    assert len(all_rows) == 37
    assert len(all_rows[0]) == 8
    phase_rows = sim2real.filter_ablation_table("4_phase")
    assert len(phase_rows) == 5
    assert all(r[0] == "4_phase" for r in phase_rows)


def test_build_ui_includes_sim2real_tab() -> None:
    import app

    demo = app.build_ui()
    tab_labels = [
        getattr(block, "label", None)
        for block in demo.blocks.values()
        if block.__class__.__name__ == "Tab"
    ]
    assert "Sim2Real & Scope" in tab_labels
    elem_ids = {getattr(block, "elem_id", None) for block in demo.blocks.values()}
    assert "sim2real-glossary" in elem_ids


def test_self_contained_glossary_and_guides_define_key_terms() -> None:
    for required in (
        "Zenodo",
        "H-Acc",
        "False Positives",
        "thresh",
        "nms_dist",
        "noise_frac",
        "B0",
        "ph0",
        "ph1",
        "GRPDLY",
        "Out-of-Distribution",
    ):
        assert required in sim2real.GLOSSARY_MD, f"Missing glossary term: {required}"
    assert "How to read this chart" in sim2real.SENSITIVITY_GUIDE_MD
    assert "Zenodo S8" in sim2real.FACTOR_SECTION_INTRO_MD
    assert "How to read this table" in sim2real.TABLE_GUIDE_MD
    for row in ABLATION_ROWS:
        desc = row["what_it_tests"]
        assert desc.endswith("."), f"Expected full sentence for {row['condition']}: {desc!r}"
        assert len(desc) >= 40, f"Description too terse for {row['condition']}: {desc!r}"


def test_public_sim2real_contains_no_collaborator_data() -> None:
    """Public GUI modules must report public Zenodo benchmarks only (keep collaborator data local)."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for rel in ("app.py", "app_ui/sim2real.py", "app_ui/sim2real_data.py"):
        text = (root / rel).read_text(encoding="utf-8").lower()
        for forbidden in ("raghisa", "2bretoh", "2ipr", "2buone", "r_h_acc", "r_match"):
            assert forbidden not in text, f"Collaborator token {forbidden!r} leaked into {rel}"
