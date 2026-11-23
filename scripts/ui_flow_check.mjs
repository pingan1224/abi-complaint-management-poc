// End-to-end UI check with screenshots: generate -> reassign -> stale -> regenerate -> confirm -> history.
//   node scripts/ui_flow_check.mjs <out-prefix>      (app must be running on http://127.0.0.1:8501)
import { chromium } from 'playwright';

const prefix = process.argv[2] || 'ui';
const url = 'http://127.0.0.1:8501';
const complaint = 'Yesterday I found a $52 charge on my card that I did not make.';
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2 });
const shot = (name) => page.screenshot({ path: `${prefix}_${name}.png`, fullPage: true });
try {
  await page.goto(url);
  await page.getByRole('textbox').first().waitFor({ timeout: 30000 });
  await shot('1_empty');

  await page.getByRole('textbox').first().fill(complaint);
  await page.keyboard.press('Control+Enter');
  await page.getByRole('button', { name: /generate/i }).click();
  await page.getByText(/Regenerate|Retry/i).first().waitFor({ timeout: 180000 });
  await page.waitForTimeout(1500);
  log('generated');
  await shot('2_generated');

  // Reassign the team (first decision select) to a different value.
  const team = page.getByRole('combobox').nth(1);
  await team.click();
  await page.getByRole('option', { name: 'Card Fraud & Security' }).click();
  for (const i of [2, 3]) {           // fill any pending decision fields
    const box = page.getByRole('combobox').nth(i);
    const v = await box.inputValue().catch(() => '');
    await box.click();
    const opts = page.getByRole('option');
    await opts.nth((await opts.count()) - 1).click();
    log('set field', i, 'was', v);
  }
  await page.waitForTimeout(1500);
  const stale = await page.getByText(/out of date|stale|outdated/i).count();
  log('stale banner', stale);
  await shot('3_reassigned');

  await page.getByRole('button', { name: /Regenerate/i }).click();
  await page.waitForTimeout(1000);
  await page.getByRole('button', { name: /Confirm/i }).waitFor({ timeout: 180000 });
  await page.waitForFunction(() => [...document.querySelectorAll('button')].some(b => /confirm/i.test(b.innerText) && !b.disabled), null, { timeout: 180000 });
  await page.getByRole('button', { name: /Confirm/i }).click();
  await page.getByText(/Confirmed|Saved/i).first().waitFor({ timeout: 30000 });
  log('confirmed');
  await shot('4_confirmed');

  await page.getByRole('tab', { name: /History/i }).click();
  await page.waitForTimeout(2000);
  await shot('5_history');
  log('OK');
} catch (e) {
  log('FAIL', e.message.split('\n')[0]);
  await shot('error');
  process.exitCode = 1;
} finally {
  await browser.close();
}
