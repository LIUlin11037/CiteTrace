import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import { Icon } from '../components/Primitives'

export type ToastTone = 'info' | 'error' | 'success'

type Toast = {
  id: number
  tone: ToastTone
  tag: string
  message: string
}

type ToastApi = {
  push: (tone: ToastTone, message: string, tag?: string) => void
}

const ToastContext = createContext<ToastApi>({ push: () => {} })

const TONE_TAG: Record<ToastTone, string> = {
  info: 'INFO',
  error: 'ERROR',
  success: 'OK',
}

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([])
  const seq = useRef(0)

  const push = useCallback((tone: ToastTone, message: string, tag?: string) => {
    seq.current += 1
    const id = seq.current
    setToasts((prev) => [...prev.slice(-3), { id, tone, tag: tag ?? TONE_TAG[tone], message }])
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id))
    }, 5200)
  }, [])

  const api = useMemo(() => ({ push }), [push])

  return (
    <ToastContext.Provider value={api}>
      {children}
      <div className="toasts" role="status" aria-live="polite">
        {toasts.map((toast) => (
          <div key={toast.id} className={`toast toast--${toast.tone}`}>
            <span className="toast__tag">{toast.tag}</span>
            <span className="grow">{toast.message}</span>
            <button
              type="button"
              className="toast__close"
              aria-label="关闭提示"
              onClick={() => setToasts((prev) => prev.filter((t) => t.id !== toast.id))}
            >
              <Icon name="x" size={12} />
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  )
}

export function useToast(): ToastApi {
  return useContext(ToastContext)
}
