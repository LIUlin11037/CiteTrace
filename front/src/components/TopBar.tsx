import { Icon } from './Primitives'
import { formatClock } from '../lib/format'
import { useNow } from '../hooks/useNow'
import type { ApiMode } from '../api'

export type Route = { name: 'home' } | { name: 'task'; id: string }

export function TopBar({
  route,
  onNavigate,
  taskId,
  mode,
  health,
  theme,
  onToggleTheme,
}: {
  route: Route
  onNavigate: (route: Route) => void
  taskId: string | null
  mode: ApiMode
  health: 'unknown' | 'ok' | 'down'
  theme: 'dark' | 'light'
  onToggleTheme: () => void
}) {
  const now = useNow()

  const linkTone = mode === 'mock' ? 'accent' : health === 'ok' ? 'green' : health === 'down' ? 'red' : ''
  const linkText = mode === 'mock' ? 'SIMULATOR' : health === 'ok' ? 'ONLINE' : health === 'down' ? 'OFFLINE' : 'PROBING'

  return (
    <header className="topbar">
      <button type="button" className="brand" onClick={() => onNavigate({ name: 'home' })} title="返回入口">
        <svg className="brand__glyph" viewBox="0 0 24 24" aria-hidden="true">
          <path d="M4 0h20v14l-6 6H0V4z" fill="currentColor" opacity="0.16" />
          <path d="M5 6h14v3H5zM5 12h9v3H5z" fill="currentColor" />
          <path d="M20 14v6h-6z" fill="currentColor" />
        </svg>
        <span>
          <span className="brand__name">CITETRACE</span>
          <span className="brand__sub" style={{ display: 'block' }}>
            DEEP RESEARCH TERMINAL
          </span>
        </span>
      </button>

      <nav className="topbar__nav" aria-label="主导航">
        <button
          type="button"
          className="topnav"
          aria-current={route.name === 'home' ? 'page' : undefined}
          onClick={() => onNavigate({ name: 'home' })}
        >
          <span className="topnav__idx">01</span>
          新建课题
        </button>
        <button
          type="button"
          className="topnav"
          aria-current={route.name === 'task' ? 'page' : undefined}
          disabled={!taskId}
          onClick={() => taskId && onNavigate({ name: 'task', id: taskId })}
          style={!taskId ? { opacity: 0.35, cursor: 'not-allowed' } : undefined}
        >
          <span className="topnav__idx">02</span>
          任务面板
        </button>
      </nav>

      <div className="topbar__right">
        <span className="readout">
          <span className="readout__k">LINK</span>
          <span className={`badge badge--${linkTone}`} style={{ height: 20 }}>
            <span className="badge__dot" />
            {linkText}
          </span>
        </span>
        <span className="readout">
          <span className="readout__k">MODE</span>
          {mode === 'mock' ? '模拟后端' : '真实后端'}
        </span>
        <span className="readout">
          <span className="readout__k">T</span>
          {formatClock(new Date(now))}
        </span>
        <button
          type="button"
          className="btn btn--ghost btn--sm"
          onClick={onToggleTheme}
          aria-label={theme === 'dark' ? '切换到白板模式' : '切换到暗色模式'}
          title={theme === 'dark' ? '白板模式' : '暗色模式'}
        >
          <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
        </button>
      </div>
    </header>
  )
}
