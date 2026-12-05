/**
 * 单个任务的客户端状态控制器（无 React 依赖）。
 *
 * 依据：前端文档 §2「任务生命周期与状态」、§3「错误响应与重试」、
 * §4「SSE 事件与重连」、§6「前端模块与部署边界」。
 *
 * 关键约定：
 * - 任务快照与最终报告是刷新/恢复时的持久化数据源
 * - 换任务、审批、续跑后丢弃旧订阅实例的回调与旧请求的响应
 * - 新建连接对象没有原游标 → 同步重置预览，避免重复拼接尾部回放
 * - 同一运行内序号跳跃 → 提示预览缺段
 * - 连接错误属于传输问题，由快照确认执行是否失败
 */

import type { ResearchApi } from '../api'
import { isApiError, toDisplayMessage } from '../api/errors'
import type { DownloadKind, EventStreamLike, StreamMessage } from '../api/http'
import type {
  ApprovalInterrupt,
  ReportResponse,
  ResearchPlan,
  TaskSnapshot,
  TaskStatus,
} from '../api/types'
import { isActiveStatus } from '../api/types'
import { parseEventId, triggerDownload } from '../lib/format'
import { clearDraft, clearPlan, markPlanDecision, savePlan } from '../lib/storage'

export type ConnectionState = 'idle' | 'connecting' | 'open' | 'reconnecting' | 'closed'

export type EventLogItem = {
  key: string
  seq: string
  event: string
  detail: string
  tone: 'normal' | 'done' | 'warn' | 'err'
  at: number
}

export type PendingAction = 'approve' | 'reject' | 'continue' | 'delete' | null

export type TaskState = {
  id: string
  snapshot: TaskSnapshot | null
  loading: boolean
  refreshing: boolean
  missing: boolean
  loadError: string | null
  connection: ConnectionState
  liveStage: string | null
  pendingInterrupt: ApprovalInterrupt | null
  streamError: string | null
  retryAt: number | null
  preview: string
  previewIsFinal: boolean
  gap: boolean
  events: EventLogItem[]
  eventCount: number
  lastEventAt: number
  report: ReportResponse | null
  reportLoading: boolean
  reportError: string | null
  pending: PendingAction
  downloading: DownloadKind | null
  actionError: string | null
  snapshotAt: number
  /** 本轮运行开始时间（订阅建立时）。 */
  runStartedAt: number
  /** 当前阶段开始时间。 */
  stageStartedAt: number
  /** 计划中的子问题数量，0 表示未知（中途打开的任务）。 */
  planTotal: number
}

const EVENT_LOG_LIMIT = 240
const POLL_INTERVAL = 5000
/** 自动重连超过该时间仍未恢复，就重建连接对象。 */
const RECREATE_WATCHDOG = 8000
const REFRESH_THROTTLE = 2500
const PREVIEW_FLUSH_MS = 70

function initialState(id: string): TaskState {
  return {
    id,
    snapshot: null,
    loading: true,
    refreshing: false,
    missing: false,
    loadError: null,
    connection: 'idle',
    liveStage: null,
    pendingInterrupt: null,
    streamError: null,
    retryAt: null,
    preview: '',
    previewIsFinal: false,
    gap: false,
    events: [],
    eventCount: 0,
    lastEventAt: 0,
    report: null,
    reportLoading: false,
    reportError: null,
    pending: null,
    downloading: null,
    actionError: null,
    snapshotAt: 0,
    runStartedAt: 0,
    stageStartedAt: 0,
    planTotal: 0,
  }
}

export class TaskController {
  readonly id: string

  private api: ResearchApi
  private state: TaskState
  private listeners = new Set<() => void>()
  private disposed = false

  private stream: EventStreamLike | null = null
  private subToken = 0
  private reqVersion = 0
  private reportVersion = 0
  private cursor: { runId: string | null; seq: number } = { runId: null, seq: -1 }
  private previewBuffer = ''
  private flushTimer = 0
  private refreshTimer = 0
  private recreateTimer = 0
  private lastRefreshAt = 0
  private errorCount = 0
  private logSeq = 0
  private pollTimer = 0
  private stageKey: string | null = null
  private onMissing: ((id: string) => void) | undefined

  constructor(id: string, api: ResearchApi, onMissing?: (id: string) => void) {
    this.id = id
    this.api = api
    this.onMissing = onMissing
    this.state = initialState(id)
  }

  // ------------------------------------------------------------------
  // 外部存储接口
  // ------------------------------------------------------------------

  getState = (): TaskState => this.state

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  private patch(next: Partial<TaskState> | ((prev: TaskState) => Partial<TaskState>)): void {
    if (this.disposed) return
    const delta = typeof next === 'function' ? next(this.state) : next
    this.state = { ...this.state, ...delta }
    this.listeners.forEach((listener) => listener())
  }

  // ------------------------------------------------------------------
  // 派生视图
  // ------------------------------------------------------------------

  /** 合并本地事件后的有效状态（interrupt / model_wait 先于快照到达时使用）。 */
  get status(): TaskStatus | null {
    const snap = this.state.snapshot
    if (!snap) return null
    if (this.state.pendingInterrupt && isActiveStatus(snap.status)) return 'awaiting_approval'
    if (this.state.retryAt && snap.status === 'running') return 'waiting_model'
    return snap.status
  }

  get interrupt(): ApprovalInterrupt | null {
    return this.state.snapshot?.interrupt ?? this.state.pendingInterrupt
  }

  get stage(): string | null {
    return this.state.liveStage ?? this.state.snapshot?.stage ?? null
  }

  // ------------------------------------------------------------------
  // 生命周期
  // ------------------------------------------------------------------

  /** 打开任务：先读快照，再决定是否订阅。可在 dispose 之后重新打开（StrictMode 双挂载）。 */
  open(): void {
    this.disposed = false
    this.lastRefreshAt = 0
    void this.refresh(true)
  }

  dispose(): void {
    this.disposed = true
    window.clearTimeout(this.flushTimer)
    window.clearTimeout(this.refreshTimer)
    window.clearTimeout(this.recreateTimer)
    window.clearInterval(this.pollTimer)
    this.flushTimer = 0
    this.refreshTimer = 0
    this.pollTimer = 0
    this.closeStream()
    this.listeners.clear()
  }

  // ------------------------------------------------------------------
  // 订阅
  // ------------------------------------------------------------------

  private closeStream(): void {
    this.subToken += 1
    window.clearTimeout(this.recreateTimer)
    const stream = this.stream
    this.stream = null
    if (stream) {
      stream.onmessage = null
      stream.onerror = null
      stream.onopen = null
      stream.close()
    }
  }

  private setStage(stage: string | null): void {
    if (stage === this.stageKey) return
    this.stageKey = stage
    this.patch({ liveStage: stage, stageStartedAt: Date.now() })
  }

  /**
   * 活动期间定时轮询快照：SSE 的节点事件不含子问题 ID，
   * 分支完成情况只能从快照获取（文档 §2、§4）。
   */
  private ensurePolling(active: boolean): void {
    if (active && !this.pollTimer) {
      this.pollTimer = window.setInterval(() => void this.refresh(true), POLL_INTERVAL)
    } else if (!active && this.pollTimer) {
      window.clearInterval(this.pollTimer)
      this.pollTimer = 0
    }
  }

  /** 新建连接对象没有原游标：重置预览，避免重复拼接尾部回放。 */
  private resetPreview(): void {
    this.previewBuffer = ''
    window.clearTimeout(this.flushTimer)
    this.flushTimer = 0
    this.stageKey = null
    this.patch({
      preview: '',
      previewIsFinal: false,
      gap: false,
      liveStage: null,
      stageStartedAt: Date.now(),
      streamError: null,
    })
  }

  /** 新一轮运行（审批 / 续跑后）：预览与游标一起重置。 */
  private resetPreviewAndCursor(): void {
    this.cursor = { runId: null, seq: -1 }
    this.resetPreview()
  }

  private subscribeStream(): void {
    if (this.disposed) return
    this.closeStream()

    const token = this.subToken
    let stream: EventStreamLike
    try {
      stream = this.api.openStream(this.id)
    } catch (error) {
      this.patch({ connection: 'closed', loadError: toDisplayMessage(error) })
      return
    }

    this.stream = stream
    this.errorCount = 0
    this.patch({ connection: 'connecting', runStartedAt: Date.now() })

    const current = (): boolean => token === this.subToken && !this.disposed

    stream.onopen = () => {
      if (!current()) return
      window.clearTimeout(this.recreateTimer)
      this.errorCount = 0
      this.patch({ connection: 'open' })
    }

    stream.onmessage = (message: StreamMessage) => {
      if (!current()) return
      let payload: Record<string, unknown>
      try {
        payload = JSON.parse(message.data) as Record<string, unknown>
      } catch {
        return
      }
      this.handleFrame(payload, message.lastEventId)
    }

    stream.addEventListener('done', () => {
      if (!current()) return
      this.closeStream()
      this.patch({ connection: 'closed' })
      void this.refresh(true)
    })

    stream.onerror = () => {
      if (!current()) return
      this.errorCount += 1
      this.patch({ connection: 'reconnecting' })
      // 重连期间节流查询快照，由快照决定是否保留自动重连
      this.scheduleRefresh()

      // 看门狗：自动重连迟迟不成功（连接静默失效）时，退避后重建连接。
      // 新建对象没有原游标 → 预览与游标同步重置。
      window.clearTimeout(this.recreateTimer)
      const backoff =
        this.errorCount >= 3 ? Math.min(10_000, 2000 * this.errorCount) : RECREATE_WATCHDOG
      this.recreateTimer = window.setTimeout(() => {
        if (!current()) return
        if (this.state.connection === 'open') return
        const status = this.state.snapshot?.status
        if (status && isActiveStatus(status)) {
          // 保留游标：重建后若同一运行内序号跳跃，仍能提示预览缺段；
          // 若服务端回放了已收过的帧，也会按序号去重。
          this.resetPreview()
          this.subscribeStream()
        }
      }, backoff)
    }
  }

  private appendPreview(token: string): void {
    this.previewBuffer += token
    if (this.flushTimer) return
    this.flushTimer = window.setTimeout(() => {
      this.flushTimer = 0
      this.patch({ preview: this.previewBuffer })
    }, PREVIEW_FLUSH_MS)
  }

  private pushLog(item: Omit<EventLogItem, 'key' | 'at'>): void {
    this.logSeq += 1
    const key = `${item.seq}-${this.logSeq}`
    this.patch((prev) => ({
      events: [...prev.events, { ...item, key, at: Date.now() }].slice(-EVENT_LOG_LIMIT),
      eventCount: prev.eventCount + 1,
      lastEventAt: Date.now(),
    }))
  }

  // ------------------------------------------------------------------
  // 快照
  // ------------------------------------------------------------------

  private applySnapshot(snapshot: TaskSnapshot): void {
    // 服务端只在等待审批时返回计划：趁机存一份本地快照，供后续只读回看
    if (snapshot.interrupt?.plan) savePlan(this.id, snapshot.interrupt.plan, 'pending')

    this.patch((prev) => ({
      snapshot,
      loading: false,
      refreshing: false,
      missing: false,
      loadError: null,
      snapshotAt: Date.now(),
      pendingInterrupt:
        snapshot.interrupt || !isActiveStatus(snapshot.status) ? null : prev.pendingInterrupt,
      retryAt:
        snapshot.status === 'waiting_model' && snapshot.retry_in_seconds != null
          ? Date.now() + snapshot.retry_in_seconds * 1000
          : null,
    }))

    const active = isActiveStatus(snapshot.status)
    this.ensurePolling(active)

    if (!this.state.liveStage && snapshot.stage) this.setStage(snapshot.stage)

    if (active) {
      if (!this.stream) this.subscribeStream()
    } else {
      this.closeStream()
      this.patch({ connection: 'closed' })
      if (snapshot.status === 'completed' && !this.state.report) void this.loadReport()
    }
  }

  async refresh(force = false): Promise<void> {
    if (this.disposed) return
    if (!force && Date.now() - this.lastRefreshAt < REFRESH_THROTTLE) return
    this.lastRefreshAt = Date.now()

    const version = ++this.reqVersion
    this.patch({ refreshing: true })
    try {
      const snapshot = await this.api.getStatus(this.id)
      if (version !== this.reqVersion || this.disposed) return
      this.applySnapshot(snapshot)
    } catch (error) {
      if (version !== this.reqVersion || this.disposed) return
      if (isApiError(error) && error.isNotFound) {
        this.closeStream()
        this.patch({
          loading: false,
          refreshing: false,
          missing: true,
          snapshot: null,
          connection: 'closed',
          loadError: '任务不存在或已删除（HTTP 404）',
        })
        this.onMissing?.(this.id)
        return
      }
      this.patch({ loading: false, refreshing: false, loadError: toDisplayMessage(error) })
    }
  }

  private scheduleRefresh(): void {
    if (this.refreshTimer) return
    this.refreshTimer = window.setTimeout(() => {
      this.refreshTimer = 0
      void this.refresh(true)
    }, 1200)
  }

  // ------------------------------------------------------------------
  // 事件帧
  // ------------------------------------------------------------------

  private handleFrame(payload: Record<string, unknown>, lastEventId: string): void {
    const event = String(payload.event ?? 'message')
    const meta = parseEventId(lastEventId)
    if (meta) {
      // 只有漏掉「写作片段」才会让预览缺段；阶段事件缺失不影响预览内容
      const isStream = event === 'on_chat_model_stream'
      if (this.cursor.runId !== meta.runId) {
        // 后端从 1 开始发帧，首帧序号大于 1 才表明前面有缺段。
        if (meta.seq > 1 && isStream) this.patch({ gap: true })
        this.cursor = { runId: meta.runId, seq: meta.seq }
      } else if (meta.seq <= this.cursor.seq) {
        return
      } else {
        if (meta.seq > this.cursor.seq + 1 && isStream) {
          this.patch({ gap: true })
        }
        this.cursor.seq = meta.seq
      }
    }

    const name = typeof payload.name === 'string' ? payload.name : ''
    const node = typeof payload.node === 'string' ? payload.node : name
    const seqLabel = meta ? String(meta.seq) : '--'

    switch (event) {
      case 'on_chain_start':
      case 'on_chain_end':
        this.setStage(node || null)
        this.pushLog({ seq: seqLabel, event, detail: node, tone: 'normal' })
        // 分支详情只能从快照获取：researcher 结束时补一次节流刷新
        if (event === 'on_chain_end' && node === 'researcher') this.scheduleRefresh()
        break

      case 'on_chat_model_stream': {
        const token = typeof payload.token === 'string' ? payload.token : ''
        if (token) this.appendPreview(token)
        this.pushLog({ seq: seqLabel, event, detail: `+${token.length} 字`, tone: 'normal' })
        break
      }

      case 'interrupt': {
        const interrupt = payload.interrupt as ApprovalInterrupt | undefined
        if (interrupt) {
          this.patch({ pendingInterrupt: interrupt })
          if (interrupt.plan) savePlan(this.id, interrupt.plan, 'pending')
        }
        this.pushLog({
          seq: seqLabel,
          event,
          detail: interrupt?.plan
            ? `待审批 · ${interrupt.plan.sub_questions.length} 个子问题`
            : '待审批',
          tone: 'warn',
        })
        break
      }

      case 'report': {
        const report = typeof payload.report === 'string' ? payload.report : ''
        const sources = Array.isArray(payload.sources) ? payload.sources : []
        if (report) {
          this.previewBuffer = report
          window.clearTimeout(this.flushTimer)
          this.flushTimer = 0
          this.patch({
            preview: report,
            previewIsFinal: true,
            report: { topic: this.state.snapshot?.topic ?? '', report, sources },
            reportError: null,
          })
        }
        this.pushLog({
          seq: seqLabel,
          event,
          detail: `成稿 ${report.length} 字 · ${sources.length} 条来源`,
          tone: 'done',
        })
        break
      }

      case 'model_wait': {
        const seconds = Number(payload.retry_in_seconds ?? 0)
        if (this.state.snapshot?.status !== 'waiting_model' || this.state.retryAt === null) {
          this.patch({ retryAt: Date.now() + seconds * 1000 })
        }
        this.pushLog({
          seq: seqLabel,
          event,
          detail: `等待模型重试 ${seconds}s`,
          tone: 'warn',
        })
        break
      }

      case 'model_resume': {
        // 清理上次写作的临时预览，等待新片段
        this.previewBuffer = ''
        window.clearTimeout(this.flushTimer)
        this.flushTimer = 0
        this.patch({ preview: '', previewIsFinal: false, retryAt: null })
        if (typeof payload.stage === 'string') this.setStage(payload.stage)
        this.pushLog({
          seq: seqLabel,
          event,
          detail: `重试开始 · ${String(payload.stage ?? '')}`,
          tone: 'normal',
        })
        break
      }

      case 'error': {
        const message = typeof payload.message === 'string' ? payload.message : '任务执行出错'
        this.patch({ streamError: message })
        this.pushLog({ seq: seqLabel, event, detail: message, tone: 'err' })
        void this.refresh(true)
        break
      }

      default:
        this.pushLog({ seq: seqLabel, event, detail: '', tone: 'normal' })
    }
  }

  // ------------------------------------------------------------------
  // 写操作
  // ------------------------------------------------------------------

  private async afterResume(): Promise<void> {
    this.resetPreviewAndCursor()
    clearDraft(this.id)
    this.subscribeStream()
    await this.refresh(true)
  }

  async approve(editedPlan: ResearchPlan | null): Promise<boolean> {
    const total =
      editedPlan?.sub_questions.length ?? this.interrupt?.plan?.sub_questions.length ?? 0
    // 请求返回前不清除本地审批状态：否则会按过期快照提前显示「运行中」
    this.patch({ pending: 'approve', actionError: null, planTotal: total })
    try {
      await this.api.resume(this.id, { approved: true, edited_plan: editedPlan })
      const finalPlan = editedPlan ?? this.interrupt?.plan ?? null
      if (finalPlan) {
        savePlan(this.id, finalPlan, editedPlan ? 'edited' : 'approved')
      } else {
        markPlanDecision(this.id, editedPlan ? 'edited' : 'approved')
      }
      this.patch({ pending: null, pendingInterrupt: null })
      await this.afterResume()
      return true
    } catch (error) {
      const conflict = isApiError(error) && error.isConflict
      this.patch({
        pending: null,
        actionError: conflict
          ? '任务状态已变化（可能已在另一标签页审批），已刷新快照'
          : toDisplayMessage(error),
      })
      if (conflict) await this.refresh(true)
      return false
    }
  }

  async reject(): Promise<boolean> {
    this.patch({ pending: 'reject', actionError: null })
    try {
      await this.api.resume(this.id, { approved: false })
      markPlanDecision(this.id, 'rejected')
      this.patch({ pending: null, pendingInterrupt: null })
      clearDraft(this.id)
      this.resetPreviewAndCursor()
      await this.refresh(true)
      return true
    } catch (error) {
      const conflict = isApiError(error) && error.isConflict
      this.patch({
        pending: null,
        actionError: conflict ? '任务状态已变化，已刷新快照' : toDisplayMessage(error),
      })
      if (conflict) await this.refresh(true)
      return false
    }
  }

  async continueRun(): Promise<boolean> {
    this.patch({ pending: 'continue', actionError: null })
    try {
      await this.api.continueTask(this.id)
      this.patch({ pending: null })
      await this.afterResume()
      return true
    } catch (error) {
      const conflict = isApiError(error) && error.isConflict
      this.patch({
        pending: null,
        actionError: conflict
          ? '没有可续跑的阶段，或任务仍在运行，已刷新快照'
          : toDisplayMessage(error),
      })
      if (conflict) await this.refresh(true)
      return false
    }
  }

  async remove(): Promise<boolean> {
    this.patch({ pending: 'delete', actionError: null })
    try {
      await this.api.deleteTask(this.id)
      this.closeStream()
      clearDraft(this.id)
      clearPlan(this.id)
      this.patch({ pending: null })
      return true
    } catch (error) {
      this.patch({ pending: null, actionError: toDisplayMessage(error) })
      if (isApiError(error) && error.isConflict) await this.refresh(true)
      return false
    }
  }

  async loadReport(): Promise<void> {
    const version = ++this.reportVersion
    this.patch({ reportLoading: true, reportError: null })
    try {
      const report = await this.api.getReport(this.id)
      if (version !== this.reportVersion || this.disposed) return
      this.patch({
        report,
        reportLoading: false,
        reportError: null,
        preview: report.report,
        previewIsFinal: true,
      })
    } catch (error) {
      if (version !== this.reportVersion || this.disposed) return
      this.patch({ reportLoading: false, reportError: toDisplayMessage(error) })
    }
  }

  async download(kind: DownloadKind): Promise<void> {
    this.patch({ downloading: kind, actionError: null })
    try {
      const { blob, filename } = await this.api.download(this.id, kind)
      triggerDownload(blob, filename)
      this.patch({ downloading: null })
    } catch (error) {
      this.patch({ downloading: null, actionError: toDisplayMessage(error) })
      if (isApiError(error) && error.isConflict) await this.refresh(true)
    }
  }

  clearActionError(): void {
    this.patch({ actionError: null })
  }
}
