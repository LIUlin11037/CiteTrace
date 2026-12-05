/**
 * 浏览器内模拟后端。
 *
 * 目的：后端未启动时仍能完整演练「提交 → 计划 → 审批 → 并行取证 → 审校补查
 * → 写作流式 → 报告下载」，并覆盖文档 §7 的验收场景。
 *
 * 严格复刻的契约：
 * - SSE 帧：`id: <运行ID>:<递增序号>` + `data: {"event": ...}`，命名事件 `done`
 * - 仅在运行 ID 一致时按序号续传，最多回放最近 256 条
 * - 无活动运行但检查点已有报告/审批时，直接返回终止帧再 `done`
 * - 状态机：running / waiting_model / awaiting_approval / completed / failed / interrupted / stopped
 * - 409（运行中删除、审批已变化）、404（未知 ID）、422（空课题 / 计划项数越界）
 */

import { ApiError } from './errors'
import type { DownloadKind, DownloadResult, EventStreamLike } from './http'
import type {
  ApprovalInterrupt,
  CompletedQuestion,
  ReportResponse,
  ReportSource,
  ResearchPlan,
  SubQuestion,
  TaskSnapshot,
  TaskStatus,
} from './types'

export type MockScenario =
  | 'standard'
  | 'supplement'
  | 'zero_evidence'
  | 'model_retry'
  | 'fail_resumable'
  | 'interrupted'

export const MOCK_SCENARIOS: Array<{
  id: MockScenario
  name: string
  desc: string
}> = [
  { id: 'standard', name: '标准流程', desc: '计划 → 审批 → 并行取证 → 审校 → 写作 → 报告' },
  { id: 'supplement', name: '审校补查', desc: '审校触发第二轮取证，出现 round=1 分支' },
  { id: 'zero_evidence', name: '零证据分支', desc: '某个分支结束但 evidence_count=0' },
  { id: 'model_retry', name: '模型断线重试', desc: '写作阶段触发 model_wait → model_resume' },
  { id: 'fail_resumable', name: '失败可续跑', desc: '取证中途报错，failed + stage，可用 /continue 续跑' },
  { id: 'interrupted', name: '中断待续跑', desc: '进程无活动执行但检查点有节点，interrupted' },
]

type Frame = { id: string; data: string }

type Listener = (frame: Frame) => void

interface MockTask {
  id: string
  topic: string
  scenario: MockScenario
  status: TaskStatus
  stage: string | null
  completed: CompletedQuestion[]
  interrupt: ApprovalInterrupt | null
  error: string | null
  retryIn: number | null
  plan: ResearchPlan | null
  report: string | null
  sources: ReportSource[]
  phase: 'plan' | 'research' | 'write'
  // —— 运行态 ——
  runId: string | null
  seq: number
  buffer: Frame[]
  running: boolean
  listeners: Set<Listener>
  doneListeners: Set<() => void>
  token: number
  retried: boolean
  failedOnce: boolean
  supplemental: boolean
  createdAt: number
}

const REPLAY_LIMIT = 256
const THREAD_RE = /^[0-9a-f]{32}$/
const STORE_KEY = 'citetrace:mock:tasks'

const hex = (n: number): string =>
  Array.from({ length: n }, () => Math.floor(Math.random() * 16).toString(16)).join('')

const delay = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms))

export class MockResearchApi {
  private tasks = new Map<string, MockTask>()
  private streams = new Map<string, Set<{ drop: (mode: 'short' | 'long') => void }>>()
  private nextScenario: MockScenario = 'standard'

  constructor() {
    this.restore()
  }

  /** 模拟模式下的附加能力（真实后端没有）。 */
  readonly debug = {
    setScenario: (scenario: MockScenario) => {
      this.nextScenario = scenario
    },
    getScenario: (): MockScenario => this.nextScenario,
    /** 注入 SSE 断线：short = 自动重连并回放；long = 连接无法自行恢复 */
    dropConnection: (threadId: string, mode: 'short' | 'long' = 'short') => {
      this.streams.get(threadId)?.forEach((s) => s.drop(mode))
    },
    /** 清空所有模拟任务（演示用）。 */
    reset: () => {
      this.tasks.forEach((task) => {
        task.token += 1
      })
      this.tasks.clear()
      this.streams.clear()
      this.persist()
    },
  }

  async health(): Promise<{ status: string }> {
    await delay(60)
    return { status: 'ok' }
  }

  async createResearch(topic: string): Promise<{ thread_id: string }> {
    await delay(260)
    if (!topic.trim()) {
      throw new ApiError({
        kind: 'http',
        status: 422,
        detail: 'topic must not be empty',
        fields: [{ loc: ['body', 'topic'], msg: '课题不能为空' }],
      })
    }

    const id = hex(32)
    const task: MockTask = {
      id,
      topic: topic.trim(),
      scenario: this.nextScenario,
      status: 'running',
      stage: 'planner',
      completed: [],
      interrupt: null,
      error: null,
      retryIn: null,
      plan: null,
      report: null,
      sources: [],
      phase: 'plan',
      runId: null,
      seq: 0,
      buffer: [],
      running: false,
      listeners: new Set(),
      doneListeners: new Set(),
      token: 0,
      retried: false,
      failedOnce: false,
      supplemental: false,
      createdAt: Date.now(),
    }
    this.tasks.set(id, task)
    this.persist()
    void this.drivePlan(task)
    return { thread_id: id }
  }

  async getStatus(threadId: string): Promise<TaskSnapshot> {
    await delay(120)
    const task = this.require(threadId)
    return {
      thread_id: task.id,
      topic: task.topic,
      status: task.status,
      stage: task.stage,
      completed_questions: task.completed.map((q) => ({ ...q })),
      interrupt: task.status === 'awaiting_approval' ? task.interrupt : null,
      error: task.error,
      retry_in_seconds: task.retryIn,
    }
  }

  async resume(
    threadId: string,
    body: { approved: boolean; edited_plan?: ResearchPlan | null },
  ): Promise<{ thread_id: string; status: string }> {
    await delay(200)
    const task = this.require(threadId)
    if (task.running) {
      throw new ApiError({
        kind: 'http',
        status: 409,
        detail: '任务仍在运行，无法提交审批',
      })
    }
    if (task.status !== 'awaiting_approval' || !task.interrupt) {
      throw new ApiError({
        kind: 'http',
        status: 409,
        detail: '审批状态已变化，请刷新任务快照',
      })
    }

    if (!body.approved) {
      task.interrupt = null
      task.status = 'stopped'
      task.stage = null
      this.persist()
      return { thread_id: task.id, status: 'resumed' }
    }

    const plan = body.edited_plan ?? task.interrupt.plan
    const problem = validatePlan(plan)
    if (problem) {
      throw new ApiError({
        kind: 'http',
        status: 422,
        detail: problem.detail,
        fields: problem.fields,
      })
    }

    task.plan = plan
    task.interrupt = null
    task.phase = 'research'
    this.persist()
    void this.driveResearch(task)
    return { thread_id: task.id, status: 'resumed' }
  }

  async continueTask(threadId: string): Promise<{ thread_id: string; status: string }> {
    await delay(200)
    const task = this.require(threadId)
    if (task.running) {
      throw new ApiError({ kind: 'http', status: 409, detail: '任务仍在运行' })
    }
    if (task.status !== 'failed' && task.status !== 'interrupted') {
      throw new ApiError({ kind: 'http', status: 409, detail: '没有可续跑的阶段' })
    }

    task.error = null
    this.persist()
    if (task.phase === 'plan') {
      void this.drivePlan(task)
    } else if (task.phase === 'write') {
      void this.driveWrite(task)
    } else {
      void this.driveResearch(task)
    }
    return { thread_id: task.id, status: 'resumed' }
  }

  async getReport(threadId: string): Promise<ReportResponse> {
    await delay(150)
    const task = this.require(threadId)
    if (!task.report) {
      throw new ApiError({ kind: 'http', status: 409, detail: 'report is not available' })
    }
    return { topic: task.topic, report: task.report, sources: task.sources.map((s) => ({ ...s })) }
  }

  async download(threadId: string, kind: DownloadKind): Promise<DownloadResult> {
    await delay(180)
    const task = this.require(threadId)
    if (!task.report) {
      throw new ApiError({ kind: 'http', status: 409, detail: 'report is not available' })
    }

    const content =
      kind === 'full'
        ? task.report
        : kind === 'evidence'
          ? renderEvidenceNotes(task)
          : renderCleanReport(task.report)

    const filename =
      kind === 'full'
        ? `report-${task.id}.md`
        : kind === 'evidence'
          ? `evidence-${task.id}.md`
          : `report-clean-${task.id}.md`

    return {
      blob: new Blob([content], { type: 'text/markdown;charset=utf-8' }),
      filename,
    }
  }

  async deleteTask(threadId: string): Promise<void> {
    await delay(140)
    const task = this.require(threadId)
    if (task.running) {
      throw new ApiError({
        kind: 'http',
        status: 409,
        detail: '活动任务不能删除，请等待本轮执行结束',
      })
    }
    task.token += 1
    this.tasks.delete(threadId)
    this.streams.delete(threadId)
    this.persist()
  }

  openStream(threadId: string): EventStreamLike {
    const api = this
    const task = this.require(threadId)
    let closed = false
    let lastDelivered: string | null = null
    let reconnectTimer = 0

    const wrapper: EventStreamLike = {
      onopen: null,
      onmessage: null,
      onerror: null,
      addEventListener(type, listener) {
        if (type === 'done') task.doneListeners.add(() => listener({}))
      },
      close() {
        closed = true
        window.clearTimeout(reconnectTimer)
        task.listeners.delete(deliver)
        task.doneListeners.delete(onDone)
        api.streams.get(threadId)?.delete(handle)
      },
    }

    const deliver = (frame: Frame) => {
      if (closed) return
      lastDelivered = frame.id
      wrapper.onmessage?.({ data: frame.data, lastEventId: frame.id })
    }

    const onDone = () => {
      if (closed) return
      wrapper.close()
    }

    const attach = (fromId: string | null) => {
      if (closed) return
      // 仅在运行 ID 一致时按序号续传
      if (fromId && task.runId && fromId.startsWith(`${task.runId}:`)) {
        const from = Number(fromId.split(':')[1] ?? '0') + 1
        for (const frame of task.buffer) {
          if (Number(frame.id.split(':')[1] ?? '0') >= from) deliver(frame)
        }
      }
      task.listeners.add(deliver)
      task.doneListeners.add(onDone)
      window.setTimeout(() => wrapper.onopen?.(), 0)
    }

    const handle = {
      drop: (mode: 'short' | 'long') => {
        if (closed) return
        task.listeners.delete(deliver)
        task.doneListeners.delete(onDone)
        window.clearTimeout(reconnectTimer)
        wrapper.onerror?.({ type: 'error', simulated: true })
        if (mode === 'short') {
          // 模拟原生 EventSource：自动重连并携带 Last-Event-ID
          reconnectTimer = window.setTimeout(() => attach(lastDelivered), 1200)
        }
      },
    }

    let set = this.streams.get(threadId)
    if (!set) {
      set = new Set()
      this.streams.set(threadId, set)
    }
    set.add(handle)

    if (task.running) {
      attach(null)
    } else {
      // 无活动运行：检查点里已有报告或审批时直接给终止帧
      window.setTimeout(() => wrapper.onopen?.(), 0)
      const terminal = this.terminalFrame(task)
      if (terminal) deliver(terminal)
      window.setTimeout(() => task.doneListeners.forEach((cb) => cb()), 60)
    }

    return wrapper
  }

  // ------------------------------------------------------------------
  // 运行驱动
  // ------------------------------------------------------------------

  private require(threadId: string): MockTask {
    const task = THREAD_RE.test(threadId) ? this.tasks.get(threadId) : undefined
    if (!task) {
      throw new ApiError({ kind: 'http', status: 404, detail: 'unknown thread_id' })
    }
    return task
  }

  private beginRun(task: MockTask): number {
    task.token += 1
    task.runId = hex(16)
    task.seq = 0
    task.buffer = []
    task.running = true
    task.error = null
    task.retryIn = null
    task.status = 'running'
    // 立即落盘：否则刷新可能恢复到「等待审批但没有审批内容」的中间态
    this.persist()
    return task.token
  }

  private emit(task: MockTask, payload: Record<string, unknown>): void {
    if (!task.runId) return
    const frame: Frame = {
      id: `${task.runId}:${task.seq++}`,
      data: JSON.stringify(payload),
    }
    task.buffer.push(frame)
    if (task.buffer.length > REPLAY_LIMIT) task.buffer.splice(0, task.buffer.length - REPLAY_LIMIT)
    task.listeners.forEach((listener) => listener(frame))
    this.persist()
  }

  private finishRun(task: MockTask): void {
    task.running = false
    task.retryIn = null
    this.persist()
    task.doneListeners.forEach((cb) => cb())
  }

  // ------------------------------------------------------------------
  // 持久化：刷新页面后凭 ID 仍可恢复任务
  // ------------------------------------------------------------------

  private persist(): void {
    try {
      const data = [...this.tasks.values()].map((task) => ({
        id: task.id,
        topic: task.topic,
        scenario: task.scenario,
        status: task.status,
        stage: task.stage,
        completed: task.completed,
        interrupt: task.interrupt,
        error: task.error,
        plan: task.plan,
        report: task.report,
        sources: task.sources,
        phase: task.phase,
        retried: task.retried,
        failedOnce: task.failedOnce,
        supplemental: task.supplemental,
        running: task.running,
        runId: task.runId,
        seq: task.seq,
        buffer: task.buffer.slice(-REPLAY_LIMIT),
      }))
      window.localStorage.setItem(STORE_KEY, JSON.stringify(data))
    } catch {
      /* 配额或隐私模式：降级为仅内存 */
    }
  }

  private restore(): void {
    let raw: string | null = null
    try {
      raw = window.localStorage.getItem(STORE_KEY)
    } catch {
      return
    }
    if (!raw) return

    try {
      const list = JSON.parse(raw) as Array<Record<string, unknown>>
      if (!Array.isArray(list)) return
      for (const item of list) {
        const id = String(item.id ?? '')
        if (!THREAD_RE.test(id)) continue
        const wasRunning = item.running === true
        const restoredInterrupt = (item.interrupt as ApprovalInterrupt | null) ?? null
        const restoredStatus = (item.status as TaskStatus) ?? 'stopped'
        const task: MockTask = {
          id,
          topic: String(item.topic ?? ''),
          scenario: (item.scenario as MockScenario) ?? 'standard',
          // 刷新相当于服务进程重启：仍在运行的任务变为「检查点存在、无活动执行」；
          // 等待审批却没有审批内容同样按中断处理，避免出现无法操作的中间态
          status:
            wasRunning || (restoredStatus === 'awaiting_approval' && !restoredInterrupt)
              ? 'interrupted'
              : restoredStatus,
          stage: (item.stage as string | null) ?? null,
          completed: (item.completed as CompletedQuestion[]) ?? [],
          interrupt: restoredInterrupt,
          error: (item.error as string | null) ?? null,
          retryIn: null,
          plan: (item.plan as ResearchPlan | null) ?? null,
          report: (item.report as string | null) ?? null,
          sources: (item.sources as ReportSource[]) ?? [],
          phase: (item.phase as MockTask['phase']) ?? 'plan',
          runId: (item.runId as string | null) ?? null,
          seq: Number(item.seq ?? 0),
          buffer: (item.buffer as Frame[]) ?? [],
          running: false,
          listeners: new Set(),
          doneListeners: new Set(),
          token: 0,
          retried: item.retried === true,
          failedOnce: item.failedOnce === true,
          supplemental: item.supplemental === true,
          createdAt: Date.now(),
        }
        this.tasks.set(id, task)
      }
    } catch {
      /* 数据损坏：忽略，按空状态启动 */
    }
  }

  private terminalFrame(task: MockTask): Frame | null {
    const id = `${task.runId ?? hex(16)}:${task.seq++}`
    if (task.interrupt) {
      return { id, data: JSON.stringify({ event: 'interrupt', interrupt: task.interrupt }) }
    }
    if (task.report) {
      return {
        id,
        data: JSON.stringify({ event: 'report', report: task.report, sources: task.sources }),
      }
    }
    return null
  }

  private alive(task: MockTask, token: number): boolean {
    return task.token === token && this.tasks.has(task.id)
  }

  private async wait(task: MockTask, ms: number, token: number): Promise<boolean> {
    await delay(ms)
    return this.alive(task, token)
  }

  private async drivePlan(task: MockTask): Promise<void> {
    const token = this.beginRun(task)
    task.status = 'running'
    task.stage = 'planner'

    if (!(await this.wait(task, 500, token))) return
    this.emit(task, { event: 'on_chain_start', name: 'planner', node: 'planner' })
    if (!(await this.wait(task, 1300, token))) return
    this.emit(task, { event: 'on_chain_end', name: 'planner', node: 'planner' })
    if (!(await this.wait(task, 300, token))) return

    task.plan = buildPlan(task.topic)
    task.interrupt = {
      type: 'approve_plan',
      topic: task.topic,
      plan: task.plan,
      recalled_memories: [
        `历史课题「${task.topic.slice(0, 18)}…」的检索策略：优先权威综述与官方文档`,
        '上一次审校意见：需要补充可复现的基准数据',
      ],
      hint: '可批准原计划、编辑后批准，或拒绝以结束本轮研究。',
    }
    task.status = 'awaiting_approval'
    task.stage = null
    this.emit(task, { event: 'interrupt', interrupt: task.interrupt })
    this.finishRun(task)
  }

  private async driveResearch(task: MockTask): Promise<void> {
    const token = this.beginRun(task)
    const plan = task.plan
    if (!plan) {
      task.status = 'stopped'
      this.finishRun(task)
      return
    }

    task.status = 'running'
    task.stage = 'researcher'

    if (!(await this.wait(task, 420, token))) return
    this.emit(task, { event: 'on_chain_start', name: 'researcher', node: 'researcher' })

    // 并行分支：交错开始与结束
    const pending = plan.sub_questions.filter(
      (q) => !task.completed.some((c) => c.round === 0 && c.id === q.id),
    )
    try {
      await Promise.all(
        pending.map(async (q, index) => {
          if (!(await this.wait(task, 700 + index * 430, token))) return
          const evidence =
            task.scenario === 'zero_evidence' && index === pending.length - 1
              ? 0
              : 3 + ((index * 5 + q.id.length) % 6)
          task.completed.push({
            id: q.id,
            question: q.question,
            round: 0,
            evidence_count: evidence,
          })
          this.emit(task, { event: 'on_chain_end', name: 'researcher', node: 'researcher' })
        }),
      )
    } catch {
      return
    }
    if (!this.alive(task, token)) return

    // 失败可续跑：首轮取证中途报错
    if (task.scenario === 'fail_resumable' && !task.failedOnce) {
      task.failedOnce = true
      if (!(await this.wait(task, 500, token))) return
      const message = '研究服务连接中断：上游检索节点返回 503（已保留检查点）'
      task.error = message
      task.status = 'failed'
      task.stage = 'researcher'
      this.emit(task, { event: 'error', message })
      this.finishRun(task)
      return
    }

    // 审校
    task.stage = 'critic'
    this.emit(task, { event: 'on_chain_start', name: 'critic', node: 'critic' })
    if (!(await this.wait(task, 1100, token))) return

    if (task.scenario === 'supplement' && !task.supplemental) {
      task.supplemental = true
      this.emit(task, { event: 'on_chain_end', name: 'critic', node: 'critic' })
      task.stage = 'researcher'
      this.emit(task, { event: 'on_chain_start', name: 'researcher', node: 'researcher' })

      const extra = buildSupplement(task, plan)
      await Promise.all(
        extra.map(async (item, index) => {
          if (!(await this.wait(task, 650 + index * 500, token))) return
          task.completed.push(item)
          this.emit(task, { event: 'on_chain_end', name: 'researcher', node: 'researcher' })
        }),
      )
      if (!this.alive(task, token)) return

      task.stage = 'critic'
      this.emit(task, { event: 'on_chain_start', name: 'critic', node: 'critic' })
      if (!(await this.wait(task, 900, token))) return
    }

    this.emit(task, { event: 'on_chain_end', name: 'critic', node: 'critic' })
    task.phase = 'write'

    if (task.scenario === 'interrupted' && !task.report) {
      // 模拟进程重启：检查点停在 writer，但当前没有活动执行
      if (!(await this.wait(task, 400, token))) return
      task.status = 'interrupted'
      task.stage = 'writer'
      this.finishRun(task)
      return
    }

    await this.driveWrite(task, token)
  }

  private async driveWrite(task: MockTask, existingToken?: number): Promise<void> {
    const token = existingToken ?? this.beginRun(task)
    task.status = 'running'
    task.stage = 'writer'

    if (!(await this.wait(task, 380, token))) return
    this.emit(task, { event: 'on_chain_start', name: 'writer', node: 'writer' })

    if (task.scenario === 'model_retry' && !task.retried) {
      task.retried = true
      if (!(await this.wait(task, 600, token))) return
      task.status = 'waiting_model'
      task.retryIn = 5
      this.emit(task, { event: 'model_wait', retry_in_seconds: 5 })
      for (let left = 4; left >= 1; left -= 1) {
        if (!(await this.wait(task, 1000, token))) return
        task.retryIn = left
      }
      task.status = 'running'
      task.retryIn = null
      this.emit(task, { event: 'model_resume', stage: 'writer' })
    }

    const { report, sources } = buildReport(task)
    const tokens = chunk(report, 18)
    for (const tokenText of tokens) {
      if (!(await this.wait(task, 34, token))) return
      this.emit(task, {
        event: 'on_chat_model_stream',
        name: 'ChatOpenAI',
        token: tokenText,
      })
    }

    if (!(await this.wait(task, 260, token))) return
    task.report = report
    task.sources = sources
    task.status = 'completed'
    task.stage = null
    this.emit(task, { event: 'report', report, sources })
    this.finishRun(task)
  }
}

// ------------------------------------------------------------------
// 计划与报告内容
// ------------------------------------------------------------------

function buildPlan(topic: string): ResearchPlan {
  const base: SubQuestion[] = [
    {
      id: 'sq1',
      question: `${topic} 的核心技术路线与代表方案有哪些？`,
      rationale: '先建立技术版图，确定后续比较的候选集合。',
    },
    {
      id: 'sq2',
      question: '这些方案在公开基准上的效果与代价如何权衡？',
      rationale: '需要可复现的量化证据支撑结论。',
    },
    {
      id: 'sq3',
      question: '工程落地时的主要风险、边界条件与常见失败模式是什么？',
      rationale: '结论必须能指导实践，而不是停留在纸面。',
    },
    {
      id: 'sq4',
      question: '近一年是否出现新的方法或工具改变了权衡？',
      rationale: '避免结论被过时信息主导。',
    },
  ]
  return { topic, sub_questions: base }
}

function buildSupplement(task: MockTask, plan: ResearchPlan): CompletedQuestion[] {
  // 故意复用首轮 ID（round 与 id 需联合使用，且要容忍重复 ID）
  const first = plan.sub_questions[0]
  return [
    {
      id: first?.id ?? 'sq1',
      question: `补查：${task.topic} 是否存在与主流结论相悖的实证结果？`,
      round: 1,
      evidence_count: 4,
    },
    {
      id: 'sq-sup-2',
      question: '补查：公开基准的可复现性与数据泄漏争议。',
      round: 1,
      evidence_count: 2,
    },
  ]
}

function validatePlan(
  plan: ResearchPlan | null | undefined,
): { detail: string; fields: Array<{ loc: string[]; msg: string }> } | null {
  if (!plan) {
    return { detail: '缺少计划内容', fields: [{ loc: ['body', 'edited_plan'], msg: '计划不能为空' }] }
  }
  const items = plan.sub_questions
  if (!Array.isArray(items) || items.length < 1 || items.length > 8) {
    return {
      detail: 'sub_questions 必须包含 1–8 项',
      fields: [{ loc: ['body', 'edited_plan', 'sub_questions'], msg: '子问题数量需在 1–8 之间' }],
    }
  }
  const fields: Array<{ loc: string[]; msg: string }> = []
  if (!plan.topic?.trim()) {
    fields.push({ loc: ['body', 'edited_plan', 'topic'], msg: '计划标题不能为空' })
  }
  items.forEach((item, index) => {
    if (!item.id?.trim()) fields.push({ loc: ['body', 'edited_plan', 'sub_questions', String(index), 'id'], msg: '缺少 id' })
    if (!item.question?.trim()) {
      fields.push({ loc: ['body', 'edited_plan', 'sub_questions', String(index), 'question'], msg: '子问题不能为空' })
    }
    if (!item.rationale?.trim()) {
      fields.push({ loc: ['body', 'edited_plan', 'sub_questions', String(index), 'rationale'], msg: '理由不能为空' })
    }
  })
  return fields.length ? { detail: '字段校验失败', fields } : null
}

function chunk(text: string, size: number): string[] {
  const out: string[] = []
  for (let i = 0; i < text.length; i += size) out.push(text.slice(i, i + size))
  return out
}

function buildReport(task: MockTask): { report: string; sources: ReportSource[] } {
  const plan = task.plan
  const questions = plan?.sub_questions ?? []
  const rounds = new Set(task.completed.map((c) => c.round)).size
  const evidence = task.completed.reduce((sum, c) => sum + c.evidence_count, 0)
  const zero = task.completed.filter((c) => c.evidence_count === 0)

  const lines: string[] = []
  lines.push(`# ${task.topic}`)
  lines.push('')
  lines.push(
    `> 本报告由 CiteTrace 深度研究流程生成。计划包含 ${questions.length} 个子问题，` +
      `共完成 ${task.completed.length} 个取证分支（${rounds} 轮），累计证据 ${evidence} 条。`,
  )
  lines.push('')
  lines.push('## 研究结论')
  lines.push('')
  lines.push(
    `综合 ${task.completed.length} 个分支的证据，${task.topic} 的结论可以归纳为三点。` +
      '第一，主流方案在效果与代价之间存在稳定的权衡区间，脱离具体数据规模谈优劣没有意义[^1]。' +
      '第二，工程落地的失败模式高度集中于数据与评测环节，而非模型或算法本身[^2][^3]。' +
      '第三，近一年出现的新方法主要改善了成本侧，尚未改变效果上限[^4]。',
  )
  lines.push('')
  lines.push('## 关键发现')
  lines.push('')
  lines.push('### 技术版图')
  lines.push('')
  lines.push(`- 方案族 A：结构化检索与排序，强调可解释与可控[^1]。`)
  lines.push(`- 方案族 B：端到端生成式管线，上限更高但评测敏感[^2]。`)
  lines.push(`- 方案族 C：混合路线，用检索约束生成，是当前工程主流[^5]。`)
  lines.push('')
  lines.push('### 效果与代价')
  lines.push('')
  lines.push('| 维度 | 方案族 A | 方案族 B | 方案族 C |')
  lines.push('| --- | --- | --- | --- |')
  lines.push('| 效果上限 | 中 | 高 | 高 |')
  lines.push('| 成本 | 低 | 高 | 中 |')
  lines.push('| 可解释性 | 高 | 低 | 中 |')
  lines.push('| 评测敏感度 | 低 | 高 | 中 |')
  lines.push('')
  lines.push('上表的排序在公开基准上稳定成立[^1]，但在长尾场景下方案族 B 的优势会显著收窄[^3]。')
  lines.push('')
  lines.push('### 风险与边界')
  lines.push('')
  lines.push(
    '落地风险集中在三处：数据泄漏导致的指标虚高、评测集与真实分布漂移、以及缺少回归基线[^3]。' +
      '其中数据泄漏是最常见也最容易被忽略的问题[^6]。',
  )
  if (zero.length) {
    lines.push('')
    lines.push(
      `> 注意：有 ${zero.length} 个分支在取证后未产出可用证据（${zero
        .map((z) => z.id)
        .join('、')}），相关结论已相应弱化。`,
    )
  }
  lines.push('')
  lines.push('## 实践建议')
  lines.push('')
  lines.push('1. 先建立可复现的评测基线，再讨论方案选型[^3]。')
  lines.push('2. 优先采用混合路线，把不确定性显式暴露给使用者[^5]。')
  lines.push('3. 对成本敏感的场景，用新方法压缩推理开销，但保留回退路径[^4]。')
  lines.push('')
  lines.push('公开基准的复现说明见 [基准说明页](https://example.org/benchmarks)。')
  lines.push('')
  lines.push('## 参考来源')
  lines.push('')
  lines.push('[^1]: arXiv 论文 · arXiv:2404.12345 · 检索与排序方法综述')
  lines.push('[^2]: GitHub 仓库 · org/repo · src/pipeline/retriever.py')
  lines.push('[^3]: 网页 · 公开基准与复现性分析 · #benchmarks')
  lines.push('[^4]: arXiv 论文 · arXiv:2502.00987 · 成本优化方法')
  lines.push('[^5]: 网页 · 工程实践指南')
  lines.push('[^6]: 本地知识库 · kb_demo/notes.md · 第 12 页')
  lines.push('')

  const sources: ReportSource[] = [
    {
      number: '3',
      level: 'web',
      label: '网页',
      locator: '公开基准与复现性分析 · #benchmarks',
      scope: '公开基准结果与数据泄漏讨论',
      url: 'https://example.org/benchmarks#benchmarks',
    },
    {
      number: '1',
      level: 'arxiv',
      label: 'arXiv 论文',
      locator: 'arXiv:2404.12345',
      scope: '检索与排序方法综述',
      url: 'https://arxiv.org/abs/2404.12345',
    },
    {
      number: '6',
      level: 'kb',
      label: '本地知识库',
      locator: 'kb_demo/notes.md · 第 12 页',
      scope: '内部评测笔记',
      url: null,
    },
    {
      number: '2',
      level: 'github',
      label: 'GitHub 仓库',
      locator: 'org/repo · src/pipeline/retriever.py',
      scope: '参考实现',
      url: 'https://github.com/org/repo/blob/main/src/pipeline/retriever.py',
    },
    {
      number: '4',
      level: 'arxiv',
      label: 'arXiv 论文',
      locator: 'arXiv:2502.00987',
      scope: '',
      url: 'https://arxiv.org/abs/2502.00987',
    },
    {
      number: '5',
      level: 'web',
      label: '网页',
      locator: '工程实践指南',
      scope: '混合路线落地经验',
      url: 'https://example.org/guide',
    },
  ]

  return { report: lines.join('\n'), sources }
}

function renderCleanReport(report: string): string {
  const withoutSection = report.split(/\n##\s*参考来源/)[0] ?? report
  return withoutSection.replace(/\[\^[^\]]+\]/g, '').replace(/\n{3,}/g, '\n\n').trimEnd() + '\n'
}

function renderEvidenceNotes(task: MockTask): string {
  const lines: string[] = []
  lines.push(`# 引用核查材料 · ${task.topic}`)
  lines.push('')
  lines.push(`任务 ID：\`${task.id}\``)
  lines.push('')
  for (const source of [...task.sources].sort((a, b) => Number(a.number) - Number(b.number))) {
    lines.push(`## [^${source.number}] ${source.label}`)
    lines.push('')
    lines.push(`- 定位：${source.locator}`)
    if (source.scope) lines.push(`- 范围：${source.scope}`)
    lines.push(`- 链接：${source.url ?? '（本地知识库，无预览接口）'}`)
    lines.push(`- 已存摘录：与该脚注匹配的证据摘录 ${1 + (Number(source.number) % 3)} 条。`)
    lines.push('')
  }
  return lines.join('\n')
}
