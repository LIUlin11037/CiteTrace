/**
 * 统一错误模型。
 * 依据：前端文档 §3「错误响应与重试」。
 *
 * - 业务错误通常是 {"detail":"错误描述"}
 * - FastAPI 校验错误是 {"detail":[{"loc":[...],"msg":"..."}]}
 * - 服务端/代理异常可能是纯文本或空响应 —— 先看状态码与内容类型
 */

export type FieldError = {
  loc: string[]
  msg: string
}

export type ApiErrorKind = 'http' | 'network' | 'timeout' | 'aborted' | 'parse'

export class ApiError extends Error {
  readonly kind: ApiErrorKind
  readonly status: number
  readonly detail: string | null
  readonly fields: FieldError[]
  readonly url: string

  constructor(init: {
    kind: ApiErrorKind
    status?: number
    detail?: string | null
    fields?: FieldError[]
    url?: string
    message?: string
  }) {
    super(init.message ?? init.detail ?? ApiError.fallbackMessage(init.kind, init.status))
    this.name = 'ApiError'
    this.kind = init.kind
    this.status = init.status ?? 0
    this.detail = init.detail ?? null
    this.fields = init.fields ?? []
    this.url = init.url ?? ''
  }

  private static fallbackMessage(kind: ApiErrorKind, status?: number): string {
    switch (kind) {
      case 'network':
        return '网络不可达，无法连接研究服务'
      case 'timeout':
        return '请求超时'
      case 'aborted':
        return '请求已取消'
      case 'parse':
        return '响应格式无法解析'
      default:
        return status ? `请求失败（HTTP ${status}）` : '请求失败'
    }
  }

  get isNotFound(): boolean {
    return this.status === 404
  }

  get isConflict(): boolean {
    return this.status === 409
  }

  get isValidation(): boolean {
    return this.status === 422
  }

  get isServer(): boolean {
    return this.status >= 500
  }

  /** 结果不明的写请求（网络/超时/5xx），可能已在后台生效。 */
  get isUncertain(): boolean {
    return this.kind === 'network' || this.kind === 'timeout' || this.isServer
  }

  /** 用户可读文案。原始错误可能含内部服务信息，这里做长度裁剪。 */
  get displayMessage(): string {
    const base = this.detail?.trim() || this.message
    return base.length > 260 ? `${base.slice(0, 260)}…` : base
  }

  /** 把 422 的字段错误映射到表单字段名。 */
  fieldMessage(field: string): string | null {
    const hit = this.fields.find((f) => f.loc.some((part) => part === field))
    return hit ? hit.msg : null
  }
}

export function isApiError(value: unknown): value is ApiError {
  return value instanceof ApiError
}

export function toDisplayMessage(error: unknown): string {
  if (isApiError(error)) return error.displayMessage
  if (error instanceof Error) return error.message || '未知错误'
  return String(error ?? '未知错误')
}
