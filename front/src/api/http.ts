/**
 * HTTP 客户端：统一 API 基址、JSON 与错误解析，
 * 区分 204、JSON、SSE 与 Markdown 附件。
 * 依据：前端文档 §6「前端模块与部署边界」。
 */

import { ApiError, type FieldError } from './errors'
import type {
  KnowledgeCatalog,
  KnowledgeDocument,
  ReportResponse,
  ResearchPlan,
  SourceMode,
  TaskSnapshot,
} from './types'

/** 同源相对路径；生产部署由反向代理转发。 */
export const API_BASE = (import.meta.env.VITE_API_BASE ?? '').replace(/\/$/, '')

export const apiUrl = (path: string): string => `${API_BASE}${path}`

const DEFAULT_TIMEOUT = 20_000

/** 与原生 EventSource 同形的最小接口，便于真实与模拟实现共用订阅逻辑。 */
export type StreamMessage = { data: string; lastEventId: string }

export interface EventStreamLike {
  onopen: (() => void) | null
  onmessage: ((event: StreamMessage) => void) | null
  onerror: ((event: unknown) => void) | null
  addEventListener(type: 'done', listener: (event: unknown) => void): void
  close(): void
}

export type DownloadKind = 'full' | 'evidence' | 'clean'

export type DownloadResult = {
  blob: Blob
  filename: string
}

async function parseError(res: Response, url: string): Promise<ApiError> {
  const contentType = res.headers.get('content-type') ?? ''
  let detail: string | null = null
  let fields: FieldError[] = []

  if (contentType.includes('application/json')) {
    const body: unknown = await res.json().catch(() => null)
    if (body && typeof body === 'object' && 'detail' in body) {
      const raw = (body as { detail: unknown }).detail
      if (typeof raw === 'string') {
        detail = raw
      } else if (Array.isArray(raw)) {
        fields = raw
          .filter((item): item is Record<string, unknown> => !!item && typeof item === 'object')
          .map((item) => ({
            loc: Array.isArray(item.loc) ? item.loc.map(String) : [],
            msg: typeof item.msg === 'string' ? item.msg : '字段校验失败',
          }))
        detail = fields.length ? `字段校验失败：${fields.map((f) => f.msg).join('；')}` : null
      }
    }
  } else {
    const text = await res.text().catch(() => '')
    if (text.trim()) detail = text.trim().slice(0, 500)
  }

  return new ApiError({ kind: 'http', status: res.status, detail, fields, url })
}

async function request(
  path: string,
  init: RequestInit = {},
  timeoutMs = DEFAULT_TIMEOUT,
): Promise<Response> {
  const url = apiUrl(path)
  const controller = new AbortController()
  const timer = timeoutMs > 0 ? window.setTimeout(() => controller.abort(), timeoutMs) : 0
  const external = init.signal

  const onExternalAbort = () => controller.abort()
  external?.addEventListener('abort', onExternalAbort)

  try {
    return await fetch(url, {
      ...init,
      signal: controller.signal,
      headers: {
        Accept: 'application/json',
        ...(init.body ? { 'Content-Type': 'application/json' } : {}),
        ...(init.headers ?? {}),
      },
    })
  } catch (error) {
    if (external?.aborted) {
      throw new ApiError({ kind: 'aborted', url, message: '请求已取消' })
    }
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new ApiError({ kind: 'timeout', url })
    }
    throw new ApiError({ kind: 'network', url })
  } finally {
    if (timer) window.clearTimeout(timer)
    external?.removeEventListener('abort', onExternalAbort)
  }
}

async function json<T>(path: string, init: RequestInit = {}, timeoutMs?: number): Promise<T> {
  const res = await request(path, init, timeoutMs)
  if (!res.ok) throw await parseError(res, apiUrl(path))
  if (res.status === 204) return undefined as T
  const text = await res.text()
  if (!text) return undefined as T
  try {
    return JSON.parse(text) as T
  } catch {
    throw new ApiError({
      kind: 'parse',
      status: res.status,
      url: apiUrl(path),
      message: '响应不是合法的 JSON',
    })
  }
}

export const http = {
  health(): Promise<{ status: string; default_source_mode?: SourceMode }> {
    return json('/healthz', {}, 8_000)
  },

  createResearch(topic: string, sourceMode?: SourceMode): Promise<{ thread_id: string }> {
    return json<{ thread_id: string }>('/research', {
      method: 'POST',
      body: JSON.stringify({ topic, source_mode: sourceMode }),
    })
  },

  getKnowledgeCatalog(offset = 0): Promise<KnowledgeCatalog> {
    return json(`/knowledge-base/documents?offset=${offset}`, {}, 12_000)
  },

  uploadKnowledgeDocument(file: File): Promise<KnowledgeDocument> {
    const query = new URLSearchParams({ filename: file.name })
    return json(`/knowledge-base/documents?${query}`, {
      method: 'POST',
      body: file,
      headers: { 'Content-Type': 'application/octet-stream' },
    }, 180_000)
  },

  getStatus(threadId: string): Promise<TaskSnapshot> {
    return json<TaskSnapshot>(`/research/${encodeURIComponent(threadId)}`)
  },

  resume(
    threadId: string,
    body: { approved: boolean; edited_plan?: ResearchPlan | null },
  ): Promise<{ thread_id: string; status: string }> {
    return json(`/research/${encodeURIComponent(threadId)}/resume`, {
      method: 'POST',
      body: JSON.stringify({
        approved: body.approved,
        edited_plan: body.edited_plan ?? null,
      }),
    })
  },

  continueTask(threadId: string): Promise<{ thread_id: string; status: string }> {
    return json(`/research/${encodeURIComponent(threadId)}/continue`, { method: 'POST' })
  },

  getReport(threadId: string): Promise<ReportResponse> {
    return json<ReportResponse>(`/research/${encodeURIComponent(threadId)}/report`)
  },

  async deleteTask(threadId: string): Promise<void> {
    const res = await request(`/research/${encodeURIComponent(threadId)}`, { method: 'DELETE' })
    if (!res.ok) throw await parseError(res, apiUrl(`/research/${threadId}`))
    // 204 空响应
  },

  async download(threadId: string, kind: DownloadKind): Promise<DownloadResult> {
    const id = encodeURIComponent(threadId)
    const path =
      kind === 'full'
        ? `/research/${id}/report?download=true`
        : kind === 'evidence'
          ? `/research/${id}/report/evidence`
          : `/research/${id}/report/clean`

    const res = await request(path, { headers: { Accept: 'text/markdown, */*' } })
    if (!res.ok) throw await parseError(res, apiUrl(path))

    const blob = await res.blob()
    const fallback =
      kind === 'full'
        ? `report-${threadId}.md`
        : kind === 'evidence'
          ? `evidence-${threadId}.md`
          : `report-clean-${threadId}.md`

    return { blob, filename: filenameFromDisposition(res.headers.get('content-disposition'), fallback) }
  },

  /** 原生 EventSource：自动重连时携带 Last-Event-ID。 */
  openStream(threadId: string): EventStreamLike {
    const source = new EventSource(apiUrl(`/research/${encodeURIComponent(threadId)}/events`))
    const wrapper: EventStreamLike = {
      onopen: null,
      onmessage: null,
      onerror: null,
      addEventListener(type, listener) {
        source.addEventListener(type, listener as EventListener)
      },
      close() {
        source.close()
      },
    }
    source.onopen = () => {
      wrapper.onopen?.()
    }
    source.onmessage = (event) => {
      wrapper.onmessage?.({ data: event.data, lastEventId: event.lastEventId })
    }
    source.onerror = (event) => {
      wrapper.onerror?.(event)
    }
    return wrapper
  },
}

function filenameFromDisposition(header: string | null, fallback: string): string {
  if (!header) return fallback
  const utf8 = /filename\*\s*=\s*UTF-8''([^;]+)/i.exec(header)
  if (utf8?.[1]) {
    try {
      return decodeURIComponent(utf8[1].trim())
    } catch {
      /* 落到 ASCII 分支 */
    }
  }
  const ascii = /filename\s*=\s*"?([^";]+)"?/i.exec(header)
  return ascii?.[1]?.trim() || fallback
}
