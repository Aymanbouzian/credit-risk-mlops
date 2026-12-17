"""Optional browser checks for the running CreditLab dashboard."""

from playwright.sync_api import expect, sync_playwright

BASE = "http://127.0.0.1:8501/"


def check(browser, width, height):
    page = browser.new_page(viewport={"width": width, "height": height})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))

    def screen(heading):
        expect(page.locator("h1")).to_contain_text(heading)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), heading

    def navigate(view):
        if page.locator(".menu").is_visible():
            page.locator(".menu").click()
        page.locator(f'nav a[href="#{view}"]').click()

    def expected(months):
        row = page.request.get(BASE + "model/info").json()["example"]
        prediction = page.request.post(BASE + "predict", data=dict(row, months=months)).json()
        return f"{prediction['score']:.1%}"

    page.goto(BASE)
    screen("Same loan")
    score = page.locator("#score")
    expect(score).to_have_text(expected(24))
    page.get_by_role("button", name="Next term").click()
    expect(score).to_have_text(expected(48))
    page.get_by_role("link", name="Open simulator").click()
    screen("Loan simulator")
    months = page.locator('input[name="months"]')
    expect(months).to_have_value("48")
    expect(score).to_have_text(expected(48))
    expect(page.locator("form input, form select")).to_have_count(17)
    months.fill("73")
    expect(months).to_have_attribute("aria-invalid", "true")
    expect(page.locator("#explanation")).to_be_hidden()
    months.fill("12")
    expect(score).to_have_text(expected(12))
    page.locator("#advanced summary").click()
    page.locator('[name="purpose"]').select_option("A41")
    page.get_by_role("button", name="Restore example").click()
    expect(months).to_have_value("24")
    expect(score).to_have_text(expected(24))
    expect(page.locator(".contribution")).to_have_count(17)
    navigate("explore")
    screen("Data explorer")
    page.get_by_role("button", name="Purpose").click()
    expect(page.locator("#rates")).to_contain_text("Used car")
    navigate("performance")
    screen("Model performance")
    page.get_by_role("button", name="20%", exact=True).click()
    expect(page.locator("#capture")).to_contain_text("27 of 60")
    page.get_by_role("button", name="ROC AUC").click()
    expect(page.locator("#candidates tbody tr")).to_have_count(15)
    expect(page.locator("#calibration svg")).to_have_count(2)
    navigate("monitoring")
    screen("Drift monitor")
    expect(page.locator("tbody tr")).to_have_count(3)
    assert not errors, errors
    page.close()
    print(f"Verified the dashboard at {width} x {height}")


if __name__ == "__main__":
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch()
        for viewport in [(1360, 800), (390, 844)]:
            check(chromium, *viewport)
        chromium.close()
