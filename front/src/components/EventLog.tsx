import { useEffect, useRef } from 'react'
import type { ConnectionState, EventLogItem } from '../state/taskController'
import { Icon, Panel } from './Primitives'

const CONNECTION_LABEL: Record<ConnectionState, { text: string; tone: '' | 'cyan' | 'amber' | 'green' }> = {
  idle: { text: 'IDLE', tone: '' },
  connecting: { text: 'CONNECTING', tone: 'cyan' },
  open: { text: 'OPEN', tone: 'green' },
  reconnecting: { text: 'RECONNECTING', tone: 'amber' },
  closed: { text: 'CLOSED', tone: '' },
}

export function EventLog({
  events,
  eventCount,
  connection,
  gap,
  onSimulateDrop,
}: {
  events: EventLogItem[]
  eventCount: number
  connection: ConnectionState
  gap: boolean
  onSimulateDrop?: (mode: 'short' | 'long') => void
}) {
  const listRef = useRef<HTMLDivElement>(null)
  const pinned = useRef(true)

  useEffect(() => {
    const el = listRef.current
    if (!el || !pinned.current) return
    el.scrollTop = el.scrollHeight
  }, [events])

  const conn = CONNECTION_LABEL[connection]

  return (
    <Panel
      index="E"
      title="事件流"
      code="SSE"
      bodyClass="panel-body--flush"
      actions={
        <>
          <span className={`badge badge--${conn.tone}`} style={{ height: 20 }} data-testid="conn-badge">
            <span className="badge__dot" />
            {conn.text}
          </span>
          <span className="label">
            帧 <b style={{ color: 'var(--ink)' }}>{eventCount}</b>
          </span>
          {gap && <span className="badge badge--amber" style={{ height: 20 }}>序号缺口</span>}
        </>
      }
    >
      <div
        className="eventlog"
        ref={listRef}
        onScroll={(event) => {
          const el = event.currentTarget
          pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24
        }}
      >
        {events.length === 0 ? (
          <div className="empty" style={{ border: 0, background: 'none' }}>
            <div className="empty__title">
              <Icon name="terminal" size={18} /> 无事件
            </div>
            <div>订阅 /events 后，阶段进度与写作片段会逐帧到达。</div>
          </div>
        ) : (
          events.map((item) => (
            <div
              className={`ev${item.tone === 'done' ? ' ev--done' : ''}${
                item.tone === 'warn' ? ' ev--warn' : ''
              }${item.tone === 'err' ? ' ev--err' : ''}`}
              key={item.key}
            >
              <span className="ev__seq">{item.seq}</span>
              <span>
                <span className="ev__name">{item.event}</span>
                {item.detail && <span className="ev__detail">{item.detail}</span>}
              </span>
            </div>
          ))
        )}
      </div>

      {onSimulateDrop && (
        <div
          className="row"
          style={{ padding: '9px 12px', borderTop: '1px solid var(--line)', gap: 8, flexWrap: 'wrap' }}
        >
          <span className="label">模拟断线</span>
          <button type="button" className="btn btn--ghost btn--sm" onClick={() => onSimulateDrop('short')}>
            短断线（自动重连 + 回放）
          </button>
          <button type="button" className="btn btn--ghost btn--sm" onClick={() => onSimulateDrop('long')}>
            长断线（需重建连接）
          </button>
        </div>
      )}
    </Panel>
  )
}
