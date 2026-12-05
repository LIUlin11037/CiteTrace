import { MOCK_SCENARIOS, type ApiMode, type MockScenario } from '../api'
import type { SessionEntry } from '../lib/storage'
import { formatRelative, shortId } from '../lib/format'
import { Icon } from './Primitives'

export function Rail({
  sessions,
  currentId,
  onOpen,
  onRename,
  onDelete,
  modePreference,
  resolvedMode,
  onChangeMode,
  scenario,
  onChangeScenario,
  onNew,
  onResetMock,
}: {
  sessions: SessionEntry[]
  currentId: string | null
  onOpen: (id: string) => void
  onRename: (id: string, name: string) => void
  onDelete: (id: string) => void
  modePreference: 'auto' | 'live' | 'mock'
  resolvedMode: ApiMode
  onChangeMode: (mode: 'auto' | 'live' | 'mock') => void
  scenario: MockScenario
  onChangeScenario: (scenario: MockScenario) => void
  onNew: () => void
  onResetMock: () => void
}) {
  return (
    <aside className="rail" aria-label="最近会话与系统设置">
      <div className="rail__head">
        <span className="label label-bright">SESSIONS</span>
        <span className="label">最近会话</span>
        <span className="label" style={{ marginLeft: 'auto' }}>
          {String(sessions.length).padStart(2, '0')}
        </span>
      </div>

      <div className="rail__list">
        <button type="button" className="btn btn--primary btn--sm btn--block" onClick={onNew}>
          <Icon name="plus" />
          新建课题
        </button>

        {sessions.length === 0 ? (
          <p className="label" style={{ padding: '14px 6px', lineHeight: 1.7, textTransform: 'none', letterSpacing: '0.04em' }}>
            暂无会话。提交课题后，任务 ID 会保存在这里，刷新页面后可重新打开。
          </p>
        ) : (
          sessions.map((session) => (
            <div key={session.id} className="session-entry">
              <button
                type="button"
                className="session"
                style={{ width: '100%' }}
                aria-current={session.id === currentId}
                onClick={() => onOpen(session.id)}
              >
                <span className="session__topic">{session.name || session.topic || '（未命名课题）'}</span>
                <span className="session__meta">
                  <span>{shortId(session.id, 6, 4)}</span>
                  <span>·</span>
                  <span>{formatRelative(session.openedAt)}</span>
                </span>
              </button>
              <button
                type="button"
                className="session__action session__edit"
                aria-label={`重命名会话 ${session.name || session.topic || session.id}`}
                title="重命名会话"
                onClick={() => onRename(session.id, session.name || session.topic)}
              >
                <Icon name="edit" size={12} />
              </button>
              <button
                type="button"
                className="session__action session__del"
                aria-label={`从列表移除会话 ${session.name || session.topic || session.id}`}
                title="从本地索引移除"
                onClick={(event) => {
                  event.stopPropagation()
                  onDelete(session.id)
                }}
              >
                <Icon name="x" size={11} />
              </button>
            </div>
          ))
        )}
      </div>

      <div className="rail__foot">
        <div className="row-between">
          <span className="label">后端连接</span>
          <span className="label label-bright">{resolvedMode === 'mock' ? 'SIMULATOR' : 'LIVE API'}</span>
        </div>
        <div className="seg" role="group" aria-label="数据源模式">
          {(
            [
              ['auto', '自动'],
              ['live', '真实'],
              ['mock', '模拟'],
            ] as const
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              className="seg__btn"
              aria-pressed={modePreference === value}
              onClick={() => onChangeMode(value)}
            >
              {label}
            </button>
          ))}
        </div>

        {resolvedMode === 'mock' && (
          <div className="field">
            <label className="label" htmlFor="scenario">
              模拟场景
            </label>
            <select
              id="scenario"
              className="input"
              style={{ padding: '6px 8px', fontSize: 12.5 }}
              value={scenario}
              onChange={(event) => onChangeScenario(event.target.value as MockScenario)}
            >
              {MOCK_SCENARIOS.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name}
                </option>
              ))}
            </select>
            <span className="label" style={{ textTransform: 'none', letterSpacing: '0.03em', lineHeight: 1.5 }}>
              {MOCK_SCENARIOS.find((item) => item.id === scenario)?.desc}
            </span>
            <button type="button" className="btn btn--ghost btn--sm btn--block" onClick={onResetMock}>
              <Icon name="trash" />
              清空模拟数据
            </button>
          </div>
        )}
      </div>
    </aside>
  )
}
