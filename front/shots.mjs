import { chromium } from 'playwright-core'
import { mkdirSync } from 'node:fs'
mkdirSync('shots', { recursive: true })
const BASE = process.env.VERIFY_URL ?? 'http://localhost:5173/'
const browser = await chromium.launch({ channel: 'msedge', headless: true })
const context = await browser.newContext({ viewport: { width: 1560, height: 940 } })
const page = await context.newPage()
const errors = []
page.on('pageerror', (e) => errors.push(e.message))
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })

await page.goto(BASE, { waitUntil: 'domcontentloaded' })
await page.evaluate(() => {
  localStorage.clear()
  localStorage.setItem('citetrace:prefs', JSON.stringify({ mode: 'mock', scenario: 'supplement', version: 2 }))
})
await page.reload({ waitUntil: 'networkidle' })
await page.fill('#topic', 'Agentic RAG 发展近况')
await page.click('button[type="submit"]')
await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
await page.click('button:has-text("批准原计划")')
await page.waitForSelector('[data-testid="report-panel"]', { timeout: 60000 })
await page.waitForTimeout(700)
await page.evaluate(() => document.querySelector('.main').scrollTo(0, 0))
await page.click('[data-testid="pipe-2"]')
await page.waitForSelector('[data-testid="step-review"]', { timeout: 10000 })
await page.waitForTimeout(500)
await page.screenshot({ path: 'shots/R1-review-plan.png' })

await page.click('[data-testid="pipe-4"]')
await page.waitForTimeout(500)
await page.screenshot({ path: 'shots/R2-review-critic.png' })

console.log('errors:', errors.length ? errors : 'none')
await browser.close()
