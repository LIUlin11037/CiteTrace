import { useCallback, useEffect, useMemo, useState } from 'react'
import { getApi, liveApi, type ApiMode, type MockScenario } from './api'
import { toDisplayMessage } from './api/errors'
import type { SourceMode } from './api/types'
import { HomeView } from './components/HomeView'
import { Rail } from './components/Rail'
import { TaskView } from './components/TaskView'
import { RouteTransition } from './components/RouteTransition'
import { TopBar, type Route } from './components/TopBar'
import { Modal, Notice } from './components/Primitives'
import { ToastProvider, useToast } from './hooks/useToasts'
import { shortId } from './lib/format'
import {
  clearSessions,
  dropSession,
  loadPreferences,
  loadSessions,
  renameSession,
  savePreferences,
  upsertSession,
} from './lib/storage'

const THREAD_RE = /^[0-9a-f]{32}$/

function parseRoute(): Route {
  const match = /^#\/task\/([0-9a-f]{32})$/i.exec(window.location.hash)
  if (match) return { name: 'task', id: match[1].toLowerCase() }
  const legacyId = !window.location.hash && new URLSearchParams(window.location.search).get('thread')
  if (legacyId && THREAD_RE.test(legacyId)) return { name: 'task', id: legacyId }
  return { name: 'home' }
}

function taskMode(id: string): ApiMode {
  return loadSessions('mock').some((session) => session.id === id) ? 'mock' : 'live'
}

function Workspace() {
  const toast = useToast()
  const [prefs, setPrefs] = useState(loadPreferences)
  const [route, setRoute] = useState<Route>(parseRoute)
  const [resolvedMode, setResolvedMode] = useState<ApiMode>(() => {
    if (prefs.mode !== 'auto') return prefs.mode
    return route.name === 'task' ? taskMode(route.id) : 'live'
  })
  const [health, setHealth] = useState<'unknown' | 'ok' | 'down'>('unknown')
  const [defaultSourceMode, setDefaultSourceMode] = useState<SourceMode>()
  const [autoFallback, setAutoFallback] = useState(false)
  const [sessions, setSessions] = useState(() => loadSessions(resolvedMode))
  const [editingName, setEditingName] = useState<{ id: string; value: string } | null>(null)
  const closeRename = useCallback(() => setEditingName(null), [])
  const [lastTaskId, setLastTaskId] = useState<string | null>(null)
  // 每次进入任务路由都递增：即使回到同一个 thread_id 也重新打开（重新读取快照）
  const [navSeq, setNavSeq] = useState(0)
  const [submitting, setSubmitting] = useState(false)

  const api = useMemo(() => getApi(resolvedMode), [resolvedMode])

  // —— 主题 ——
  useEffect(() => {
    document.documentElement.dataset.theme = prefs.theme
  }, [prefs.theme])

  useEffect(() => {
    savePreferences(prefs)
  }, [prefs])

  // —— 路由（hash，刷新可恢复） ——
  useEffect(() => {
    function syncSessions() { setSessions(loadSessions(resolvedMode)) }
    syncSessions()
    window.addEventListener('storage', syncSessions)
    return () => window.removeEventListener('storage', syncSessions)
  }, [resolvedMode])

  useEffect(() => {
    const onHash = () => {
      const next = parseRoute()
      setRoute(next)
      if (next.name === 'task') {
        if (prefs.mode === 'auto') setResolvedMode(taskMode(next.id))
        setLastTaskId(next.id)
      }
    }
    window.addEventListener('hashchange', onHash)
    onHash()
    return () => window.removeEventListener('hashchange', onHash)
  }, [prefs.mode])

  useEffect(() => {
    if (route.name === 'task') setNavSeq((n) => n + 1)
  }, [route])

  const navigate = useCallback((next: Route) => {
    const hash = next.name === 'home' ? '#/' : `#/task/${next.id}`
    if (window.location.hash !== hash) window.location.hash = hash
    setRoute(next)
    if (next.name === 'task') {
      if (prefs.mode === 'auto') setResolvedMode(taskMode(next.id))
      setLastTaskId(next.id)
    }
  }, [prefs.mode])

  // —— 数据源探测 ——
  useEffect(() => {
    let cancelled = false

    const probe = async () => {
      if (prefs.mode === 'mock') {
        if (!cancelled) {
          setResolvedMode('mock')
          setHealth('ok')
          setAutoFallback(false)
        }
        return
      }

      if (!cancelled) setHealth('unknown')
      try {
        const result = await liveApi.health()
        if (cancelled) return
        if (prefs.mode === 'live' || route.name === 'home') setResolvedMode('live')
        setHealth('ok')
        setDefaultSourceMode(result.default_source_mode)
        setAutoFallback(false)
      } catch {
        if (cancelled) return
        setHealth('down')
        // 自动探测只在入口切换数据源，打开的任务始终使用原来的后端。
        if (prefs.mode === 'auto' && route.name === 'home') {
          setResolvedMode('mock')
          setAutoFallback(true)
          toast.push('info', '未检测到后端（GET /healthz 不可达），已切换到内置模拟后端', 'AUTO')
        }
      }
    }

    void probe()
    const timer = window.setInterval(() => void probe(), 30_000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [prefs.mode, route.name, toast])

  // —— 会话索引 ——
  const touchSession = useCallback((id: string, topic: string) => {
    setSessions(upsertSession(resolvedMode, { id, topic, openedAt: Date.now() }))
  }, [resolvedMode])

  const handleMissing = useCallback(
    (id: string) => {
      setSessions(dropSession(resolvedMode, id))
      toast.push('error', `任务 ${shortId(id)} 不存在或已删除，已从本地索引移除`, '404')
    },
    [resolvedMode, toast],
  )

  const handleDeleted = useCallback(
    (id: string) => {
      setSessions(dropSession(resolvedMode, id))
      navigate({ name: 'home' })
    },
    [navigate, resolvedMode],
  )

  // —— 创建任务 ——
  const handleCreate = useCallback(
    async (topic: string, sourceMode?: SourceMode): Promise<{ ok: boolean; error?: unknown }> => {
      if (submitting) return { ok: false, error: new Error('正在提交，请稍候') }
      setSubmitting(true)
      try {
        const { thread_id } = await api.createResearch(topic, sourceMode)
        touchSession(thread_id, topic)
        navigate({ name: 'task', id: thread_id })
        toast.push('success', '任务已创建，正在生成研究计划')
        return { ok: true }
      } catch (error) {
        return { ok: false, error }
      } finally {
        setSubmitting(false)
      }
    },
    [api, navigate, submitting, toast, touchSession],
  )

  const openById = useCallback(
    (raw: string): boolean => {
      const id = raw.trim().toLowerCase()
      if (!THREAD_RE.test(id)) {
        toast.push('error', 'thread_id 应为 32 位小写十六进制字符串', 'INVALID')
        return false
      }
      touchSession(id, '（按 ID 打开）')
      navigate({ name: 'task', id })
      return true
    },
    [navigate, toast, touchSession],
  )

  const setMode = (mode: 'auto' | 'live' | 'mock') => {
    if (mode !== 'auto' && mode !== resolvedMode) navigate({ name: 'home' })
    if (mode !== 'auto') setResolvedMode(mode)
    setPrefs((prev) => ({ ...prev, mode }))
  }
  const setScenario = (scenario: MockScenario) => {
    setPrefs((prev) => ({ ...prev, scenario }))
    api.debug?.setScenario(scenario)
  }

  useEffect(() => {
    api.debug?.setScenario(prefs.scenario as MockScenario)
  }, [api, prefs.scenario])

  return (
    <div className="app">
      <div className="app-backdrop" aria-hidden="true" />

      <TopBar
        route={route}
        onNavigate={navigate}
        taskId={route.name === 'task' ? route.id : lastTaskId}
        mode={resolvedMode}
        health={health}
        theme={prefs.theme}
        onToggleTheme={() =>
          setPrefs((prev) => ({ ...prev, theme: prev.theme === 'dark' ? 'light' : 'dark' }))
        }
      />

      <div className="body">
        <Rail
          sessions={sessions}
          currentId={route.name === 'task' ? route.id : null}
          onOpen={(id) => navigate({ name: 'task', id })}
          onRename={(id, value) => setEditingName({ id, value })}
          onDelete={(id) => {
            setSessions(dropSession(resolvedMode, id))
            toast.push('info', '已从本地索引移除（服务端任务未删除）')
            if (route.name === 'task' && route.id === id) navigate({ name: 'home' })
          }}
          onNew={() => navigate({ name: 'home' })}
          modePreference={prefs.mode}
          resolvedMode={resolvedMode}
          onChangeMode={setMode}
          scenario={prefs.scenario as MockScenario}
          onChangeScenario={setScenario}
          onResetMock={() => {
            api.debug?.reset()
            setSessions(clearSessions('mock'))
            navigate({ name: 'home' })
            toast.push('info', '已清空全部模拟任务与本地会话索引')
          }}
        />

        <main className="main">
          <RouteTransition routeKey={route.name === 'home' ? 'home' : `task:${route.id}`}>
            <div className="main__inner">
            {autoFallback && resolvedMode === 'mock' && (
              <Notice tone="accent" tag="AUTO">
                <div className="row-between" style={{ gap: 12, flexWrap: 'wrap' }}>
                  <span>
                    未检测到后端服务（GET /healthz）。当前使用内置模拟后端，可完整演练审批、取证、审校、写作与下载。
                  </span>
                  <button type="button" className="btn btn--ghost btn--sm" onClick={() => setMode('live')}>
                    改用真实后端
                  </button>
                </div>
              </Notice>
            )}

            {prefs.mode === 'live' && health === 'down' && (
              <Notice tone="red" tag="OFFLINE">
                <div className="row-between" style={{ gap: 12, flexWrap: 'wrap' }}>
                  <span>
                    无法连接真实后端：{toDisplayMessage(new Error('GET /healthz 失败'))}。请确认已在
                    127.0.0.1:8000 启动服务，或切换到模拟后端。
                  </span>
                  <button type="button" className="btn btn--ghost btn--sm" onClick={() => setMode('mock')}>
                    切换模拟后端
                  </button>
                </div>
              </Notice>
            )}

            {route.name === 'home' ? (
              <HomeView mode={resolvedMode} defaultSourceMode={defaultSourceMode}
                submitting={submitting} onSubmit={handleCreate} onOpenId={openById} />
            ) : (
              <TaskView
                key={`${route.id}:${navSeq}`}
                threadId={route.id}
                sessionName={sessions.find((session) => session.id === route.id)?.name}
                api={api}
                onMissing={handleMissing}
                onDeleted={handleDeleted}
                onTopic={touchSession}
                onNew={() => navigate({ name: 'home' })}
              />
            )}
            </div>
          </RouteTransition>
        </main>
      </div>

      <footer className="statusbar">
        <span>
          ROUTE <b>{route.name === 'home' ? 'ENTRY' : `TASK/${shortId(route.id, 6, 4)}`}</b>
        </span>
        <span>
          SOURCE <b>{resolvedMode === 'mock' ? 'SIMULATOR' : 'LIVE API'}</b>
        </span>
        <span>
          HEALTH <b>{resolvedMode === 'mock' ? 'OK' : health.toUpperCase()}</b>
        </span>
        <span className="statusbar__spacer" />
        <span>CITETRACE FRONTEND</span>
        <span>SSE · LAST-EVENT-ID · 32-HEX THREAD</span>
      </footer>
      {editingName && (
        <Modal
          title="重命名会话"
          onClose={closeRename}
          footer={
            <>
              <button className="btn btn--ghost" type="button" onClick={closeRename}>取消</button>
              <button className="btn btn--primary" type="submit" form="session-name-form"
                disabled={!editingName.value.trim()}>保存名称</button>
            </>
          }
        >
          <form id="session-name-form" className="field" onSubmit={(event) => {
            event.preventDefault()
            const name = editingName.value.trim()
            if (!name) return
            setSessions(renameSession(resolvedMode, editingName.id, name))
            setEditingName(null)
          }}>
            <label htmlFor="session-name">会话名称</label>
            <input id="session-name" className="input" maxLength={100} autoFocus
              value={editingName.value}
              onChange={(event) => setEditingName({ ...editingName, value: event.target.value })} />
          </form>
        </Modal>
      )}
    </div>
  )
}

export default function App() {
  return (
    <ToastProvider>
      <Workspace />
    </ToastProvider>
  )
}
