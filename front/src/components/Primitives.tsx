import { useEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { STATUS_LABEL, type TaskStatus } from '../api/types'

// ------------------------------------------------------------------
// 图标：细线、方头，贴合工业终端的线框语言
// ------------------------------------------------------------------

const PATHS = {
  plus: 'M8 3v10M3 8h10',
  trash: 'M3 5h10M6 5V3h4v2M5 5l.6 8h4.8L11 5',
  edit: 'M3 11.5V13h1.5l7.9-7.9-1.5-1.5L3 11.5zM9.8 4.7l1.5 1.5',
  refresh: 'M13 8a5 5 0 1 1-1.6-3.7M13 3v3h-3',
  download: 'M8 3v7M5 8l3 3 3-3M3 13h10',
  arrow: 'M3 8h9M9 5l3 3-3 3',
  check: 'M3 8.5l3 3 7-7',
  x: 'M4 4l8 8M12 4l-8 8',
  copy: 'M5.5 5.5h7v7h-7zM3.5 10.5v-7h7',
  alert: 'M8 3l6 10H2zM8 7v3M8 11.5v.5',
  clock: 'M8 3.5a4.5 4.5 0 1 0 0 9 4.5 4.5 0 0 0 0-9zM8 5.5V8l2 1.5',
  play: 'M5 3.5l7 4.5-7 4.5z',
  link: 'M6.5 9.5l3-3M5 8l-1.5 1.5a2.1 2.1 0 0 0 3 3L8 11M8 5l1.5-1.5a2.1 2.1 0 0 1 3 3L11 8',
  doc: 'M4 2.5h5l3 3v8H4zM9 2.5v3h3',
  search: 'M7 3.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7zM10 10l3 3',
  layers: 'M8 2.5l5.5 3-5.5 3-5.5-3zM2.5 8.5L8 11.5l5.5-3',
  up: 'M8 12V4M4.5 7.5L8 4l3.5 3.5',
  down: 'M8 4v8M4.5 8.5L8 12l3.5-3.5',
  bolt: 'M9 2L4 9h4l-1 5 5-7H8z',
  terminal: 'M3 4h10v8H3zM5.5 6.5L7.5 8l-2 1.5M8.5 10h2.5',
  grid: 'M3 3h4v4H3zM9 3h4v4H9zM3 9h4v4H3zM9 9h4v4H9z',
  sun: 'M8 5.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5zM8 2v1.5M8 12.5V14M2 8h1.5M12.5 8H14M3.8 3.8l1 1M11.2 11.2l1 1M3.8 12.2l1-1M11.2 4.8l1-1',
  moon: 'M12.5 9.5A5 5 0 0 1 6.5 3.5a5 5 0 1 0 6 6z',
} as const

export type IconName = keyof typeof PATHS

export function Icon({ name, size = 14 }: { name: IconName; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.4}
      strokeLinecap="square"
      aria-hidden="true"
      style={{ flex: 'none' }}
    >
      <path d={PATHS[name]} />
    </svg>
  )
}

// ------------------------------------------------------------------
// 面板
// ------------------------------------------------------------------

export function Panel({
  title,
  code,
  index,
  actions,
  accent,
  flat,
  bodyClass,
  className,
  testId,
  children,
}: {
  title?: ReactNode
  code?: string
  index?: string
  actions?: ReactNode
  accent?: boolean
  flat?: boolean
  bodyClass?: string
  className?: string
  testId?: string
  children: ReactNode
}) {
  return (
    <section
      className={`panel${accent ? ' panel--accent' : ''}${flat ? ' panel--flat' : ''}${className ? ` ${className}` : ''}`}
      data-testid={testId}
    >
      {title !== undefined && (
        <header className="panel-head">
          <span className="panel-head__mark" />
          {index && <span className="label label-bright">{index}</span>}
          <h2 className="panel-head__title">{title}</h2>
          {code && <span className="label panel-head__code">{code}</span>}
          {actions && <div className="panel-head__meta">{actions}</div>}
        </header>
      )}
      <div className={`panel-body${bodyClass ? ` ${bodyClass}` : ''}`}>{children}</div>
    </section>
  )
}

// ------------------------------------------------------------------
// 徽标
// ------------------------------------------------------------------

export function Badge({
  tone = '',
  pulse,
  children,
}: {
  tone?: '' | 'accent' | 'cyan' | 'green' | 'red' | 'amber' | 'violet'
  pulse?: boolean
  children: ReactNode
}) {
  return (
    <span className={`badge${tone ? ` badge--${tone}` : ''}${pulse ? ' badge--pulse' : ''}`}>
      <span className="badge__dot" />
      {children}
    </span>
  )
}

export function StatusBadge({ status }: { status: TaskStatus | null }) {
  if (!status) return <Badge>UNKNOWN</Badge>
  const meta = STATUS_LABEL[status]
  return (
    <Badge tone={meta.tone as '' | 'accent' | 'cyan' | 'green' | 'red' | 'amber'} pulse={status === 'running' || status === 'waiting_model'}>
      {meta.cn} · {meta.en}
    </Badge>
  )
}

// ------------------------------------------------------------------
// 提示 / 空态
// ------------------------------------------------------------------

export function Notice({
  tone = '',
  tag,
  children,
}: {
  tone?: '' | 'accent' | 'red' | 'amber' | 'cyan' | 'green'
  tag?: string
  children: ReactNode
}) {
  return (
    <div className={`notice${tone ? ` notice--${tone}` : ''}`} role={tone === 'red' ? 'alert' : undefined}>
      {tag && <span className="notice__tag">{tag}</span>}
      <div className="grow">{children}</div>
    </div>
  )
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <div className="empty__title">{title}</div>
      {children && <div>{children}</div>}
    </div>
  )
}

// ------------------------------------------------------------------
// 复制按钮
// ------------------------------------------------------------------

export function CopyButton({ value, label = '复制' }: { value: string; label?: string }) {
  const [done, setDone] = useState(false)
  const timer = useRef(0)

  useEffect(() => () => window.clearTimeout(timer.current), [])

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value)
    } catch {
      const area = document.createElement('textarea')
      area.value = value
      document.body.appendChild(area)
      area.select()
      document.execCommand('copy')
      area.remove()
    }
    setDone(true)
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => setDone(false), 1400)
  }

  return (
    <button type="button" className="btn btn--ghost btn--sm" onClick={copy} title={value}>
      <Icon name={done ? 'check' : 'copy'} />
      {done ? '已复制' : label}
    </button>
  )
}

// ------------------------------------------------------------------
// 模态
// ------------------------------------------------------------------

export function Modal({
  title,
  code,
  onClose,
  footer,
  children,
}: {
  title: string
  code?: string
  onClose: () => void
  footer: ReactNode
  children: ReactNode
}) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    if (!ref.current?.contains(document.activeElement)) ref.current?.focus()
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return createPortal(
    <div
      className="modal-backdrop"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose()
      }}
    >
      <div className="modal" role="dialog" aria-modal="true" aria-label={title} tabIndex={-1} ref={ref}>
        <header className="panel-head">
          <span className="panel-head__mark" />
          <h2 className="panel-head__title">{title}</h2>
          {code && <span className="label">{code}</span>}
        </header>
        <div className="panel-body">{children}</div>
        <div className="modal__foot">{footer}</div>
      </div>
    </div>,
    document.body,
  )
}
