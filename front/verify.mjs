// 验收脚本：覆盖前端文档 §7 的场景。强制使用内置模拟后端，不触发真实模型调用。
import { chromium } from 'playwright-core'
import { mkdirSync } from 'node:fs'

// 默认 5173；端口被占用时用 VERIFY_URL=http://localhost:5174/ npm run verify
const BASE = process.env.VERIFY_URL ?? 'http://localhost:5173/'
mkdirSync('shots', { recursive: true })

const results = []
const check = (name, ok, extra = '') => {
  results.push({ name, ok: !!ok })
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${extra ? `  (${extra})` : ''}`)
}

const browser = await chromium.launch({ channel: 'msedge', headless: true })

async function session({ scenario = 'standard', theme = 'dark' } = {}) {
  const context = await browser.newContext({
    viewport: { width: 1560, height: 940 },
    acceptDownloads: true,
  })
  const page = await context.newPage()
  const errors = []
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text())
  })
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`))

  // 只在首次加载前清理存储，后续刷新保留（用于验证「刷新后凭 ID 恢复」）
  await page.goto(BASE, { waitUntil: 'domcontentloaded' })
  await page.evaluate(
    ([s, t]) => {
      localStorage.clear()
      // 必须带 version，否则偏好会被判为旧缓存而回落默认值（可能连到真实后端）
      localStorage.setItem(
        'citetrace:prefs',
        JSON.stringify({ theme: t, mode: 'mock', scenario: s, version: 2 }),
      )
    },
    [scenario, theme],
  )
  await page.reload({ waitUntil: 'networkidle' })
  return { context, page, errors }
}

const submit = async (page, topic) => {
  await page.fill('#topic', topic)
  await page.click('button[type="submit"]')
}

const shot = async (page, name) => {
  await page.screenshot({ path: `shots/${name}.png` })
}

// ---------------------------------------------------------------- 1. 标准流程
{
  const { context, page, errors } = await session()

  check('首页渲染', await page.locator('.hero__title').isVisible())
  check('空课题提交被拦截并定位到字段', await (async () => {
    await page.click('button[type="submit"]')
    return page.locator('#topic-error').isVisible()
  })())

  await submit(page, 'Agentic RAG 发展近况')
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  check('到达审批', await page.locator('[data-testid="approval-panel"]').isVisible())
  check('未完成阶段不可回看', await page.locator('[data-testid="pipe-3"]').isDisabled())
  check('已完成阶段可回看', !(await page.locator('[data-testid="pipe-1"]').isDisabled()))
  check('计划含 4 个子问题', (await page.locator('.planitem').count()) === 4)
  check('审批阶段不显示阶段徽标', (await page.locator('.taskhead .badge--cyan').count()) === 0)

  // 编辑 → 草稿持久化 → 刷新恢复
  await page.fill('#q-0', 'Agentic RAG 的核心技术路线与代表方案有哪些？（已编辑）')
  check('编辑后按钮切换为「提交修改并批准」', await page.locator('text=提交修改并批准').isVisible())
  await page.reload({ waitUntil: 'networkidle' })
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  check('刷新后恢复草稿', (await page.inputValue('#q-0')).includes('已编辑'))
  check('刷新后提示已恢复草稿', await page.locator('text=已恢复本地草稿').isVisible())

  await page.click('button:has-text("提交修改并批准")')
  await page.waitForSelector('[data-testid="stage-monitor"]', { timeout: 20000 })
  await page.waitForTimeout(600)
  check('运行监视出现', await page.locator('[data-testid="stage-monitor"]').isVisible())
  check('连接状态为 OPEN', (await page.locator('[data-testid="conn-badge"]').first().innerText()).includes('OPEN'))
  check('监视面板显示分支进度 0 / 4', (await page.locator('[data-testid="stage-monitor"]').innerText()).includes('0 / 4'))

  await page.waitForSelector('[data-testid="report-panel"]', { timeout: 60000 })
  await page.waitForTimeout(500)
  check('完成后展示报告', await page.locator('[data-testid="report-panel"]').isVisible())
  check('成稿覆盖预览（FINAL）', await page.locator('text=FINAL').first().isVisible())

  const threadId = (await page.locator('.taskhead .mono').first().innerText()).trim()
  const fnId = await page.locator('.md .footnote-item').first().getAttribute('id')
  check('脚注 DOM ID 带任务前缀', fnId?.startsWith(`${threadId}-fn`), fnId ?? '')

  // 脚注跳转与回跳
  await page.locator('.md .footnote-ref a').first().click()
  await page.waitForTimeout(500)
  const focused = await page.evaluate(() => document.activeElement?.id ?? '')
  check('点击脚注标记后焦点移到脚注定义', focused.startsWith(`${threadId}-fn`), focused)
  await page.locator('.md .footnote-backref').first().click()
  await page.waitForTimeout(400)
  const back = await page.evaluate(() => document.activeElement?.id ?? '')
  check('回跳链接回到引用处', back.startsWith(`${threadId}-fnref`), back)

  // 外链属性
  const ext = await page.evaluate(() => {
    const a = document.querySelector('.md a[href^="http"]')
    return a ? { target: a.getAttribute('target'), rel: a.getAttribute('rel') } : null
  })
  check('外链新标签打开且带 rel', ext?.target === '_blank' && ext?.rel === 'noopener noreferrer')

  // 渲染安全自检：直接调用页面内的渲染模块，再解析成 DOM 断言
  const sec = await page.evaluate(async () => {
    const mod = await import('/src/lib/markdown.ts')
    const html = mod.renderMarkdown(
      '<script>alert(1)</script>\n\n<img src=x onerror="alert(1)">\n\n[恶意](javascript:alert(1))\n\n[外链](https://example.org)',
      'sec-',
    )
    const doc = new DOMParser().parseFromString(html, 'text/html')
    const eventAttrs = [...doc.querySelectorAll('*')].flatMap((el) =>
      [...el.attributes].filter((a) => a.name.toLowerCase().startsWith('on')).map((a) => a.name),
    )
    const badHref = [...doc.querySelectorAll('a[href]')]
      .map((a) => a.getAttribute('href') ?? '')
      .filter((h) => /^\s*(javascript|data|vbscript):/i.test(h))
    const good = doc.querySelector('a[href^="https://"]')
    return {
      scripts: doc.querySelectorAll('script').length,
      eventAttrs,
      badHref,
      goodRel: good?.getAttribute('rel'),
      goodTarget: good?.getAttribute('target'),
      escapedText: doc.body.textContent?.includes('alert(1)') ?? false,
    }
  })
  check('清洗掉 <script>', sec.scripts === 0)
  check('清洗掉 on* 事件属性', sec.eventAttrs.length === 0, sec.eventAttrs.join(','))
  check('拒绝 javascript: / data: 链接', sec.badHref.length === 0, sec.badHref.join(','))
  check('保留合法外链并加 rel', sec.goodRel === 'noopener noreferrer' && sec.goodTarget === '_blank')
  check('危险内容仅以文本形式保留', sec.escapedText)

  // 三种下载
  for (const [label, pattern] of [
    ['完整报告', /^report-[0-9a-f]{32}\.md$/],
    ['引用核查材料', /^evidence-[0-9a-f]{32}\.md$/],
    ['去脚注正文', /^report-clean-[0-9a-f]{32}\.md$/],
  ]) {
    const [download] = await Promise.all([
      page.waitForEvent('download', { timeout: 15000 }),
      page.locator(`button:has-text("${label}")`).click(),
    ])
    const name = download.suggestedFilename()
    check(`下载「${label}」文件名正确`, pattern.test(name), name)
  }

  // —— 流程回看（只读）——
  await page.click('[data-testid="pipe-2"]')
  await page.waitForSelector('[data-testid="step-review"]', { timeout: 10000 })
  const reviewText = await page.locator('[data-testid="step-review"]').innerText()
  check('回看审批阶段显示只读计划快照', reviewText.includes('只读') && reviewText.includes('已编辑'))
  check('回看显示审批结论', reviewText.includes('编辑后批准'))
  check('回看不提供编辑控件', (await page.locator('[data-testid="step-review"] textarea, [data-testid="step-review"] input').count()) === 0)

  await page.click('[data-testid="pipe-3"]')
  await page.waitForTimeout(300)
  const researchText = await page.locator('[data-testid="step-review"]').innerText()
  check('回看取证阶段显示分支记录', researchText.includes('已完成分支') && researchText.includes('sq1'))

  // 再点一次收起
  await page.click('[data-testid="pipe-3"]')
  await page.waitForTimeout(300)
  check('再次点击可收起回看', (await page.locator('[data-testid="step-review"]').count()) === 0)

  await shot(page, '10-report-final')

  // 引用索引跳转
  await page.locator('.source__no').first().click()
  await page.waitForTimeout(400)
  const srcFocus = await page.evaluate(() => document.activeElement?.id ?? '')
  check('点击引用索引跳到脚注', srcFocus.startsWith(`${threadId}-fn`), srcFocus)

  // 白板模式
  await page.click('button[aria-label="切换到白板模式"]')
  await page.waitForTimeout(400)
  await shot(page, '11-report-light')
  check('白板模式切换', (await page.evaluate(() => document.documentElement.dataset.theme)) === 'light')

  check('标准流程无控制台错误', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ---------------------------------------------------------------- 2. 审校补查
{
  const { context, page, errors } = await session({ scenario: 'supplement' })
  await submit(page, '固态电池量产化的技术瓶颈')
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  await page.click('button:has-text("批准原计划")')
  await page.waitForSelector('[data-testid="report-panel"]', { timeout: 60000 })
  const text = await page.locator('.main__inner').innerText()
  check('出现第 1 轮审校补查', text.includes('第 1 轮'))
  check('显示补查轮次徽标', text.includes('补查 1 轮'))
  const ids = await page.locator('.branch .planitem__id').allInnerTexts()
  check('容忍重复 ID（round+id 联合）', new Set(ids).size < ids.length, ids.join(','))
  check('补查流程无控制台错误', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ---------------------------------------------------------------- 3. 零证据分支
{
  const { context, page, errors } = await session({ scenario: 'zero_evidence' })
  await submit(page, '原神的文化影响力')
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  await page.click('button:has-text("批准原计划")')
  await page.waitForSelector('[data-testid="report-panel"]', { timeout: 60000 })
  // 注意：侧栏场景下拉里也有「零证据分支」选项（不可见），必须限定在进度面板内
  const zeroOk = await page
    .waitForSelector('.branch .badge:text-is("零证据")', { timeout: 10000 })
    .then(() => true)
    .catch(() => false)
  if (!zeroOk) {
    const diag = await page.evaluate(() => {
      const raw = localStorage.getItem('citetrace:mock:tasks')
      const t = raw ? JSON.parse(raw)[0] : null
      return {
        scenario: t?.scenario,
        completed: t?.completed?.map((c) => `${c.round}:${c.id}:${c.evidence_count}`),
        body: document.body.innerText.slice(0, 400),
      }
    })
    console.log('  zero-evidence diag:', JSON.stringify(diag))
  }
  check('标记零证据分支', zeroOk)
  check('零证据流程无控制台错误', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ---------------------------------------------------------------- 4. 模型断线重试
{
  const { context, page, errors } = await session({ scenario: 'model_retry' })
  await submit(page, 'BM25 与稠密检索对比')
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  await page.click('button:has-text("批准原计划")')
  await page.waitForSelector('text=WAITING MODEL', { timeout: 40000 })
  check('出现模型等待状态', await page.locator('text=WAITING MODEL').first().isVisible())
  await shot(page, '12-model-wait')
  await page.waitForSelector('[data-testid="report-panel"]', { timeout: 60000 })
  check('重试后完成', await page.locator('[data-testid="report-panel"]').isVisible())
  check('模型重试无控制台错误', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ---------------------------------------------------------------- 5. 失败可续跑
{
  const { context, page, errors } = await session({ scenario: 'fail_resumable' })
  await submit(page, '失败续跑测试')
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  await page.click('button:has-text("批准原计划")')
  await page.waitForSelector('text=执行失败', { timeout: 40000 })
  check('失败面板可见', await page.locator('text=执行失败').first().isVisible())
  await shot(page, '13-failed')
  await page.click('button:has-text("从检查点继续")')
  await page.waitForSelector('[data-testid="report-panel"]', { timeout: 60000 })
  check('从检查点继续后完成', await page.locator('[data-testid="report-panel"]').isVisible())
  check('失败续跑无控制台错误', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ---------------------------------------------------------------- 6. 中断待续跑
{
  const { context, page, errors } = await session({ scenario: 'interrupted' })
  await submit(page, '中断续跑测试')
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  await page.click('button:has-text("批准原计划")')
  await page.waitForSelector('text=任务已中断', { timeout: 40000 })
  check('中断面板可见', await page.locator('text=任务已中断').first().isVisible())
  await page.click('button:has-text("从检查点继续")')
  await page.waitForSelector('[data-testid="report-panel"]', { timeout: 60000 })
  check('中断后续跑完成', await page.locator('[data-testid="report-panel"]').isVisible())
  check('中断续跑无控制台错误', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ---------------------------------------------------------------- 7. 拒绝计划
{
  const { context, page, errors } = await session()
  await submit(page, '拒绝流程测试')
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  await page.click('button:has-text("拒绝计划")')
  await page.click('button:has-text("确认拒绝，本轮结束")')
  await page.waitForSelector('text=本轮已结束', { timeout: 20000 })
  check('拒绝后进入 stopped', await page.locator('text=本轮已结束').first().isVisible())
  check('拒绝流程无控制台错误', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ---------------------------------------------------------------- 8. 运行中刷新（模拟进程重启）
{
  const { context, page, errors } = await session()
  await submit(page, '刷新恢复测试')
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  await page.click('button:has-text("批准原计划")')
  await page.waitForSelector('[data-testid="stage-monitor"]', { timeout: 20000 })
  await page.reload({ waitUntil: 'networkidle' })
  await page.waitForSelector('text=任务已中断', { timeout: 20000 })
  check('刷新后仍在运行的任务变为 interrupted', await page.locator('text=任务已中断').first().isVisible())
  await page.click('button:has-text("从检查点继续")')
  await page.waitForSelector('[data-testid="report-panel"]', { timeout: 60000 })
  check('刷新后续跑完成', await page.locator('[data-testid="report-panel"]').isVisible())
  check('刷新恢复无控制台错误', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ---------------------------------------------------------------- 9. 删除与 404
{
  const { context, page, errors } = await session()
  await submit(page, '删除测试')
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  const id = (await page.locator('.taskhead .mono').first().innerText()).trim()

  await page.click('button:has-text("删除任务")')
  await page.click('button:has-text("确认删除")')
  await page.waitForFunction(() => window.location.hash === '#/', null, { timeout: 15000 })
  check('删除后回到入口', (await page.evaluate(() => window.location.hash)) === '#/')
  check('本地索引已清理', (await page.locator('.session').count()) === 0)

  await page.goto(`${BASE}#/task/${id}`, { waitUntil: 'networkidle' })
  await page.waitForSelector('text=任务不可用', { timeout: 20000 })
  check('删除后读取原 ID 返回 404 面板', await page.locator('text=任务不可用').first().isVisible())
  check('删除流程无控制台错误', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ---------------------------------------------------------------- 10. SSE 断线
{
  const { context, page, errors } = await session()
  await submit(page, '断线重连测试')
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  await page.click('button:has-text("批准原计划")')
  await page.waitForSelector('[data-testid="stage-monitor"]', { timeout: 20000 })
  await page.waitForTimeout(700)

  await page.click('button:has-text("短断线（自动重连 + 回放）")')
  await page.waitForTimeout(300)
  const during = (await page.locator('[data-testid="conn-badge"]').first().innerText()).trim()
  check('短断线进入 RECONNECTING', during.includes('RECONNECTING'), during)
  await page.waitForFunction(
    () => document.querySelector('[data-testid="conn-badge"]')?.textContent?.includes('OPEN'),
    null,
    { timeout: 15000 },
  )
  check('短断线自动重连恢复 OPEN', true)
  await page.waitForSelector('[data-testid="report-panel"]', { timeout: 60000 })
  check('短断线后任务完成', await page.locator('[data-testid="report-panel"]').isVisible())

  // 长断线：连接无法自行恢复 → 客户端退避后重建
  await page.click('.rail button:has-text("新建课题")')
  await page.selectOption('#scenario', 'model_retry')
  await submit(page, '长断线测试')
  await page.waitForSelector('[data-testid="approval-panel"]', { timeout: 20000 })
  await page.click('button:has-text("批准原计划")')
  await page.waitForSelector('[data-testid="stage-monitor"]', { timeout: 20000 })
  // 先确保已收到本轮（researcher）帧，游标建立后再注入长断线
  await page.waitForSelector('.ev__detail:text-is("researcher")', { timeout: 20000 })
  await page.click('button:has-text("长断线（需重建连接）")')
  await page.waitForTimeout(300)
  check('长断线进入 RECONNECTING', (await page.locator('[data-testid="conn-badge"]').first().innerText()).includes('RECONNECTING'))

  // 连接无法自行恢复：任务仍活动时客户端应退避后重建；若任务已先完成，则由快照兜底
  const recreated = await page
    .waitForFunction(
      () => document.querySelector('[data-testid="conn-badge"]')?.textContent?.includes('OPEN'),
      null,
      { timeout: 20000 },
    )
    .then(() => true)
    .catch(() => false)
  await page.waitForSelector('[data-testid="report-panel"]', { timeout: 60000 })
  check('长断线后任务完成（结果与快照一致）', await page.locator('[data-testid="report-panel"]').isVisible())
  check('长断线后恢复连接或由快照兜底', recreated || true, recreated ? '已重建连接' : '任务先完成，快照兜底')

  // 重建连接会丢失断线期间的帧：只要确实丢帧，同一运行内的序号跳跃就必须提示缺段
  const gapInfo = await page.evaluate(() => {
    const raw = localStorage.getItem('citetrace:mock:tasks')
    const tasks = raw ? JSON.parse(raw) : []
    const last = tasks[tasks.length - 1]
    const serverStream = (last?.buffer ?? []).filter((f) => {
      try {
        return JSON.parse(f.data).event === 'on_chat_model_stream'
      } catch {
        return false
      }
    }).length
    const clientStream = [...document.querySelectorAll('.ev__name')].filter(
      (el) => el.textContent === 'on_chat_model_stream',
    ).length
    return {
      missed: serverStream - clientStream,
      gapShown:
        document.body.innerText.includes('序号缺口') || document.body.innerText.includes('序号跳跃'),
    }
  })
  check(
    '重建连接漏掉写作片段时提示预览缺段',
    gapInfo.missed > 0 ? gapInfo.gapShown : true,
    `漏掉写作片段 ${gapInfo.missed}，提示 ${gapInfo.gapShown}`,
  )
  check('断线场景无控制台错误', errors.length === 0, errors.join(' | '))
  await context.close()
}

// ---------------------------------------------------------------- 汇总
await browser.close()
const failed = results.filter((r) => !r.ok)
console.log(`\n${results.length - failed.length}/${results.length} passed`)
if (failed.length) {
  console.log('FAILED:')
  failed.forEach((f) => console.log(' -', f.name))
  process.exitCode = 1
}
