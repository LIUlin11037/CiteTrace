const pad = (n: number, len = 2): string => String(n).padStart(len, '0')

export function shortId(id: string, head = 8, tail = 6): string {
  if (!id || id.length <= head + tail + 1) return id
  return `${id.slice(0, head)}…${id.slice(-tail)}`
}

export function formatClock(date: Date): string {
  return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
}

export function formatDateTime(ts: number): string {
  const d = new Date(ts)
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(
    d.getMinutes(),
  )}`
}

export function formatRelative(ts: number, now = Date.now()): string {
  const diff = Math.max(0, Math.round((now - ts) / 1000))
  if (diff < 5) return '刚刚'
  if (diff < 60) return `${diff} 秒前`
  if (diff < 3600) return `${Math.floor(diff / 60)} 分钟前`
  if (diff < 86400) return `${Math.floor(diff / 3600)} 小时前`
  return `${Math.floor(diff / 86400)} 天前`
}

export function formatCount(n: number): string {
  return n.toLocaleString('zh-CN')
}

export function countChars(text: string): number {
  return Array.from(text).length
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`
}

export function parseEventId(id: string): { runId: string; seq: number } | null {
  if (!id) return null
  const idx = id.lastIndexOf(':')
  if (idx <= 0) return null
  const seq = Number(id.slice(idx + 1))
  if (!Number.isFinite(seq)) return null
  return { runId: id.slice(0, idx), seq }
}

/** 把保存的 Blob 交给浏览器下载。 */
export function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.rel = 'noopener'
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 4000)
}
