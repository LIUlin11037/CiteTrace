/**
 * 本地持久化：最近会话索引、审批草稿、界面偏好。
 * 依据：前端文档 §3「创建任务和重开会话」、§7「到达审批后刷新或换标签页」。
 *
 * 注意：本地只保存最小索引与草稿，任务状态一律以服务端快照为准。
 */

import type { ApiMode } from '../api'

const PREFIX = 'citetrace:'

function read<T>(key: string, fallback: T): T {
  try {
    const raw = window.localStorage.getItem(PREFIX + key)
    if (!raw) return fallback
    return JSON.parse(raw) as T
  } catch {
    return fallback
  }
}

function write(key: string, value: unknown): void {
  try {
    window.localStorage.setItem(PREFIX + key, JSON.stringify(value))
  } catch {
    /* 隐私模式或配额已满：忽略，功能降级为不持久化 */
  }
}

function remove(key: string): void {
  try {
    window.localStorage.removeItem(PREFIX + key)
  } catch {
    /* ignore */
  }
}

export const storage = { read, write, remove }

// ------------------------------------------------------------------
// 最近会话
// ------------------------------------------------------------------

export type SessionEntry = {
  id: string
  topic: string
  openedAt: number
  name?: string
}

const SESSIONS_KEY = 'sessions'
const SESSIONS_LIMIT = 24

const sessionKey = (mode: ApiMode) => (mode === 'mock' ? 'sessions:mock' : SESSIONS_KEY)

export function loadSessions(mode: ApiMode): SessionEntry[] {
  const list = read<SessionEntry[]>(sessionKey(mode), [])
  if (!Array.isArray(list)) return []
  return list.filter((s) => s && typeof s.id === 'string' && /^[0-9a-f]{32}$/.test(s.id))
}

function saveSessions(mode: ApiMode, list: SessionEntry[]): void {
  write(sessionKey(mode), list.slice(0, SESSIONS_LIMIT))
}

export function upsertSession(mode: ApiMode, entry: SessionEntry): SessionEntry[] {
  const list = loadSessions(mode)
  const existing = list.find((session) => session.id === entry.id)
  const next = [{ ...existing, ...entry }, ...list.filter((session) => session.id !== entry.id)]
    .slice(0, SESSIONS_LIMIT)
  saveSessions(mode, next)
  return next
}

export function renameSession(mode: ApiMode, id: string, name: string): SessionEntry[] {
  const next = loadSessions(mode).map((session) => session.id === id ? { ...session, name } : session)
  saveSessions(mode, next)
  return next
}

export function clearSessions(mode: ApiMode): SessionEntry[] {
  const list = loadSessions(mode)
  list.forEach((s) => {
    remove(`draft:${s.id}`)
    remove(`report:${s.id}`)
    remove(`plan:${s.id}`)
  })
  saveSessions(mode, [])
  return []
}

export function dropSession(mode: ApiMode, id: string): SessionEntry[] {
  const next = loadSessions(mode).filter((s) => s.id !== id)
  saveSessions(mode, next)
  remove(`draft:${id}`)
  remove(`report:${id}`)
  remove(`plan:${id}`)
  return next
}

// ------------------------------------------------------------------
// 审批草稿（刷新或换标签页后可恢复）
// ------------------------------------------------------------------

export type StoredDraft = {
  plan: unknown
  dirty: boolean
  savedAt: number
}

export function loadDraft<T>(threadId: string): { plan: T; dirty: boolean; savedAt: number } | null {
  const value = read<StoredDraft | null>(`draft:${threadId}`, null)
  if (!value || !value.plan) return null
  return { plan: value.plan as T, dirty: !!value.dirty, savedAt: value.savedAt ?? 0 }
}

export function saveDraft(threadId: string, plan: unknown, dirty: boolean): void {
  write(`draft:${threadId}`, { plan, dirty, savedAt: Date.now() } satisfies StoredDraft)
}

export function clearDraft(threadId: string): void {
  remove(`draft:${threadId}`)
}

// ------------------------------------------------------------------
// 阶段记录（只读回看）
// 服务端只在 awaiting_approval 时返回 interrupt，审批通过后不再返回计划内容，
// 因此审批时把计划快照按 thread_id 存到本地，供流程回看使用。
// ------------------------------------------------------------------

export type PlanDecision = 'pending' | 'approved' | 'edited' | 'rejected'

export type StoredPlan = {
  plan: unknown
  decision: PlanDecision
  at: number
}

export function loadPlan<T>(threadId: string): { plan: T; decision: PlanDecision; at: number } | null {
  const value = read<StoredPlan | null>(`plan:${threadId}`, null)
  if (!value || !value.plan) return null
  return {
    plan: value.plan as T,
    decision: value.decision ?? 'pending',
    at: value.at ?? 0,
  }
}

export function savePlan(threadId: string, plan: unknown, decision: PlanDecision): void {
  write(`plan:${threadId}`, { plan, decision, at: Date.now() } satisfies StoredPlan)
}

/** 只更新审批结论，保留原计划快照。 */
export function markPlanDecision(threadId: string, decision: PlanDecision): void {
  const value = read<StoredPlan | null>(`plan:${threadId}`, null)
  if (!value) return
  write(`plan:${threadId}`, { ...value, decision, at: Date.now() } satisfies StoredPlan)
}

export function clearPlan(threadId: string): void {
  remove(`plan:${threadId}`)
}

// ------------------------------------------------------------------
// 界面偏好
// ------------------------------------------------------------------

export type Preferences = {
  theme: 'dark' | 'light'
  mode: 'auto' | 'live' | 'mock'
  scenario: string
}

/** 偏好结构变更时递增：旧缓存按新默认值处理。 */
const PREFS_VERSION = 2
const PREFS_KEY = 'prefs'

/** 默认界面为白板（亮色）模式。 */
const DEFAULT_THEME: Preferences['theme'] = 'light'

export function loadPreferences(): Preferences {
  const value = read<Partial<Preferences> & { version?: number }>(PREFS_KEY, {})
  const valid = value.version === PREFS_VERSION
  return {
    theme:
      valid && (value.theme === 'dark' || value.theme === 'light') ? value.theme : DEFAULT_THEME,
    mode: valid && (value.mode === 'live' || value.mode === 'mock' || value.mode === 'auto')
      ? value.mode : 'live',
    scenario: valid && typeof value.scenario === 'string' ? value.scenario : 'standard',
  }
}

export function savePreferences(prefs: Preferences): void {
  write(PREFS_KEY, { ...prefs, version: PREFS_VERSION })
}
