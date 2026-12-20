"""Playwright browser test for the Sim2Real & Scope tab."""

from __future__ import annotations

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import Page, expect  # noqa: E402

pytestmark = pytest.mark.browser


def test_sim2real_tab_renders_charts_and_switches_factor(page: Page, served_app_url: str) -> None:
    page.goto(served_app_url, wait_until="domcontentloaded")
    tab = page.get_by_role("tab", name="Sim2Real & Scope")
    expect(tab).to_be_visible()
    tab.click()

    expect(
        page.get_by_text("Why This Tab Exists & How MolDeTr Reads a 1H NMR Spectrum", exact=False)
    ).to_be_visible(timeout=15_000)
    expect(page.locator("#sim2real-sensitivity-plot")).to_be_visible()
    expect(page.locator("#sim2real-factor-plot")).to_be_visible()
    expect(page.locator("#sim2real-table")).to_be_visible()

    # Switch factor dropdown to Baseline Roll & Tilt and verify guide updates
    factor_input = page.locator("#sim2real-factor input").first
    factor_input.click()
    page.get_by_role("option", name="Baseline Roll & Tilt").click()
    expect(page.locator("#sim2real-guide")).to_contain_text("13.6%", timeout=10_000)
