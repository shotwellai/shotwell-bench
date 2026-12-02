"""Render the article charts from a local copy of the website (python3 -m http.server 8766 at the website root)."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
NEW = ['Gemini 4 Neon', 'Gemini 4 Hydrogen']
HIDE = """() => { for (const el of document.querySelectorAll('body *')) { const p = getComputedStyle(el).position; if ((p === 'fixed' || p === 'sticky') && !el.closest('.prose')) el.style.display = 'none'; } }"""
BOLD = """(names) => {
  const link = document.createElement('link'); link.rel = 'stylesheet';
  link.href = 'https://fonts.googleapis.com/css2?family=Outfit:wght@700&family=IBM+Plex+Mono:wght@700&display=swap';
  document.head.append(link);
  let n = 0;
  for (const el of document.querySelectorAll('.score-model, text.cost-label')) {
    if (names.includes(el.textContent.trim())) { el.style.fontWeight = '700'; n += 1; }
  }
  return n;
}"""
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome')
    pg = b.new_page(viewport={'width': 1100, 'height': 900}, device_scale_factor=2)
    pg.goto('http://127.0.0.1:8766/blog/shotwell-bench/', wait_until='domcontentloaded')
    pg.wait_for_selector('#score-grid .score-row'); pg.wait_for_selector('#cost-chart svg text.cost-label')
    pg.evaluate(HIDE); pg.evaluate('document.fonts.ready'); pg.wait_for_timeout(1500)
    cost = pg.locator('#cost-chart').locator('xpath=ancestor::figure[1]')
    pg.locator('.score-results').screenshot(path=OUT / 'scores-all-models.png')
    cost.screenshot(path=OUT / 'pareto-all-models.png')
    n = pg.evaluate(BOLD, NEW)
    pg.evaluate('document.fonts.ready'); pg.wait_for_timeout(2500)
    pg.locator('[data-score-kind="segmentation"]').screenshot(path=OUT / 'headline-segmentation.png')
    pg.locator('[data-score-kind="description"]').screenshot(path=OUT / 'headline-description.png')
    cost.screenshot(path=OUT / 'headline-pareto.png')
    frontier = pg.evaluate("[...document.querySelectorAll('#cost-mobile-list .frontier')].map(e => e.textContent)")
    points = pg.evaluate("[...document.querySelectorAll('#cost-chart circle.cost-point title')].map(e => e.textContent)")
    print('bolded', n, 'rows', pg.locator('#score-grid .score-row').count(), 'updated:', pg.locator('.post-meta').inner_text())
    print('caveat:', pg.locator('#score-caveat').inner_text())
    print('frontier:', frontier)
    print('\n'.join(points))
    b.close()
