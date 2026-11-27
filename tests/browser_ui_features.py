"""Verify password eye toggle, User/Admin login switcher, retractable sidebar, and interactive graphs."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8001')
    parser.add_argument('--executable', required=True)
    args = parser.parse_args()
    artifacts = Path(__file__).resolve().parents[1] / 'private_data' / 'browser_qa'
    artifacts.mkdir(parents=True, exist_ok=True)
    errors = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=args.executable)
        page = browser.new_page(viewport={'width': 1440, 'height': 1000}, reduced_motion='reduce')
        page.on('pageerror', lambda error: errors.append(str(error)))

        # 1. Login page: eye icon toggle + User/Admin role switcher
        page.goto(args.url + '/login')
        pw = page.locator('#password')
        toggle = page.locator('#togglePassword')
        expect(pw).to_have_attribute('type', 'password')
        expect(toggle).to_have_attribute('aria-label', 'Show password')
        expect(toggle).to_have_attribute('aria-pressed', 'false')
        pw.fill('Preview admin password!')
        toggle.click()
        expect(pw).to_have_attribute('type', 'text')
        expect(toggle).to_have_attribute('aria-label', 'Hide password')
        expect(toggle).to_have_attribute('aria-pressed', 'true')
        toggle.click()
        expect(pw).to_have_attribute('type', 'password')

        # Default tab is User; trying Admin creds under User tab returns 403 & preserves inputs
        expect(page.get_by_role('tab', name='User', exact=True)).to_have_attribute('aria-selected', 'true')
        page.locator('#username').fill('preview-admin')
        page.get_by_role('button', name='Sign in', exact=True).click()
        expect(page.locator('#error')).to_contain_text('Admin account')
        expect(page.locator('#username')).to_have_value('preview-admin')
        expect(pw).to_have_value('Preview admin password!')

        # One-click Switch to Admin button switches role tab while preserving inputs
        page.get_by_role('button', name='Switch to Admin', exact=True).click()
        expect(page.get_by_role('tab', name='Admin', exact=True)).to_have_attribute('aria-selected', 'true')
        expect(page.locator('#username')).to_have_value('preview-admin')
        page.get_by_role('button', name='Sign in', exact=True).click()
        expect(page.get_by_role('heading', name='Farm administration', exact=True)).to_be_visible()

        # Verify Admin dashboard interactive bar chart
        admin_chart = page.locator('[data-chart-id="admin-farms"]')
        expect(admin_chart).to_be_visible()
        expect(admin_chart.locator('rect.chart-bar')).to_have_count(2)
        expect(admin_chart.locator('rect.chart-bar').last).to_be_visible()

        # 2. Modal password eye icon toggle ("Set your password")
        page.locator('#passwordButton').click()
        modal = page.locator('#formDialog')
        expect(modal).to_be_visible()
        cur_pw = modal.locator('input[name="current_password"]')
        cur_toggle = modal.locator('[data-password-toggle]').first
        expect(cur_pw).to_have_attribute('type', 'password')
        cur_toggle.click()
        expect(cur_pw).to_have_attribute('type', 'text')
        expect(cur_toggle).to_have_attribute('aria-pressed', 'true')
        modal.locator('#cancelDialog').click()
        expect(modal).not_to_be_visible()

        # 3. Retractable side panel on desktop + persistence across reload
        sidebar = page.locator('#sidebar')
        sb_toggle = page.locator('#sidebarToggle')
        expect(sb_toggle).to_have_attribute('aria-expanded', 'true')
        assert page.evaluate("document.querySelector('#sidebar').getBoundingClientRect().right > 200")
        assert page.evaluate("parseFloat(getComputedStyle(document.querySelector('.workspace')).marginLeft) > 200")

        sb_toggle.click()
        expect(sb_toggle).to_have_attribute('aria-expanded', 'false')
        expect(page.locator('body')).to_have_class('sidebar-collapsed')
        assert page.evaluate("document.querySelector('#sidebar').getBoundingClientRect().right <= 0")
        assert page.evaluate("parseFloat(getComputedStyle(document.querySelector('.workspace')).marginLeft) === 0")

        page.reload()
        expect(page.get_by_role('heading', name='Farm administration', exact=True)).to_be_visible()
        expect(page.locator('#sidebarToggle')).to_have_attribute('aria-expanded', 'false')
        assert page.evaluate("document.querySelector('#sidebar').getBoundingClientRect().right <= 0")

        page.locator('#sidebarToggle').click()
        expect(page.locator('#sidebarToggle')).to_have_attribute('aria-expanded', 'true')
        assert page.evaluate("document.querySelector('#sidebar').getBoundingClientRect().right > 200")

        # 4. Sign out as Admin -> redirects to /login?role=admin with Admin tab pre-selected;
        # verify Admin tab rejects farmer creds, then switch to User and sign in as farmer
        page.get_by_role('button', name='Sign out', exact=True).click()
        expect(page.get_by_role('tab', name='Admin', exact=True)).to_have_attribute('aria-selected', 'true')
        page.locator('#username').fill('preview-farmer')
        page.locator('#password').fill('Preview farmer password!')
        page.get_by_role('button', name='Sign in', exact=True).click()
        expect(page.locator('#error')).to_contain_text('User account')
        page.get_by_role('button', name='Switch to User', exact=True).click()
        expect(page.get_by_role('tab', name='User', exact=True)).to_have_attribute('aria-selected', 'true')
        page.get_by_role('button', name='Sign in', exact=True).click()
        expect(page.get_by_role('heading', name='Dashboard', exact=True)).to_be_visible()

        # 5. Interactive graphs on Dashboard & Analytics
        pop_widget = page.locator('[data-chart-id="dash-population"]')
        mort_widget = page.locator('[data-chart-id="dash-mortality"]')
        expect(pop_widget.locator('.charts svg')).to_have_count(1)
        expect(mort_widget.locator('.charts svg')).to_have_count(1)
        expect(page.locator('.charts svg')).to_have_count(2)

        # Hover shows tooltip + crosshair + active ring
        hit_box = pop_widget.locator('.chart-hit-area').bounding_box()
        assert hit_box is not None
        page.mouse.move(hit_box['x'] + hit_box['width'] * 0.5, hit_box['y'] + hit_box['height'] * 0.5)
        expect(pop_widget.locator('.chart-tooltip')).to_be_visible()
        expect(pop_widget.locator('.chart-crosshair')).not_to_have_attribute('hidden', '')
        expect(pop_widget.locator('.chart-active-rings circle').first).to_be_visible()

        # Click pins tooltip
        page.mouse.click(hit_box['x'] + hit_box['width'] * 0.5, hit_box['y'] + hit_box['height'] * 0.5)
        expect(pop_widget.locator('.chart-tooltip-pin')).to_be_visible()

        # Mode switching: Area -> Bar -> Line -> Area
        expect(pop_widget.locator('polygon')).to_have_count(1)
        pop_widget.get_by_role('button', name='Bar', exact=True).click()
        assert pop_widget.locator('rect.chart-bar').count() >= 1
        pop_widget.get_by_role('button', name='Line', exact=True).click()
        expect(pop_widget.locator('polygon')).to_have_count(0)
        expect(pop_widget.locator('polyline')).to_have_count(1)
        pop_widget.get_by_role('button', name='Area', exact=True).click()
        expect(pop_widget.locator('polygon')).to_have_count(1)

        # Legend toggle on multi-series mortality chart
        series_btns = mort_widget.locator('.chart-legend-btn')
        expect(series_btns).to_have_count(2)
        series_btns.nth(0).click()
        expect(series_btns.nth(0)).to_have_attribute('aria-pressed', 'false')
        expect(mort_widget.locator('.chart-series')).to_have_count(1)
        series_btns.nth(0).click()
        expect(series_btns.nth(0)).to_have_attribute('aria-pressed', 'true')
        expect(mort_widget.locator('.chart-series')).to_have_count(2)

        # Drag-to-zoom and Reset zoom
        page.mouse.move(hit_box['x'] + hit_box['width'] * 0.15, hit_box['y'] + hit_box['height'] * 0.5)
        page.mouse.down()
        page.mouse.move(hit_box['x'] + hit_box['width'] * 0.65, hit_box['y'] + hit_box['height'] * 0.5, steps=6)
        page.mouse.up()
        reset_btn = pop_widget.get_by_role('button', name='Reset zoom', exact=True)
        expect(reset_btn).to_be_visible()
        reset_btn.click()
        expect(reset_btn).to_have_count(0)

        page.screenshot(path=str(artifacts / 'ui-features-desktop.png'), full_page=True)

        # 6. Mobile responsiveness (390x844): drawer, backdrop, charts, zero overflow
        page.set_viewport_size({'width': 390, 'height': 844})
        assert page.evaluate("document.querySelector('#sidebar').getBoundingClientRect().right <= 0")
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'Mobile dashboard overflows horizontally'

        page.get_by_role('button', name='Open navigation', exact=True).click()
        expect(page.locator('#sidebarBackdrop')).to_be_visible()
        assert page.evaluate("document.querySelector('#sidebar').getBoundingClientRect().right > 200")
        page.locator('#sidebarBackdrop').click(position={'x': 320, 'y': 300})
        expect(page.locator('#sidebarBackdrop')).to_be_hidden()
        assert page.evaluate("document.querySelector('#sidebar').getBoundingClientRect().right <= 0")

        # Navigate to Food Management and check categorical bar chart on mobile
        page.get_by_role('button', name='Open navigation', exact=True).click()
        page.get_by_role('button', name='Food Management', exact=True).click()
        expect(page.locator('[data-chart-id="food-share"]')).to_be_visible()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'Mobile food page overflows horizontally'
        page.screenshot(path=str(artifacts / 'ui-features-mobile.png'), full_page=True)

        browser.close()

    if errors:
        raise AssertionError('Browser JavaScript errors: ' + json.dumps(errors))
    print('Passed: password eye icon, User/Admin login switcher, retractable sidebar, and interactive graphs on desktop and mobile.')


if __name__ == '__main__':
    main()
