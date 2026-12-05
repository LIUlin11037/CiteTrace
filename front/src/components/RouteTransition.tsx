/**
 * 路由切换过渡：三层色带（墨 → 黄 → 画布）从左向右**单向扫过一次**。
 *
 * - 只有一段动作：色带扫过中点（画面被完全盖住）时替换内容，扫完后直接露出新界面，
 *   不再有「盖住再反向揭开」的来回
 * - 盖住期间渲染冻结的旧内容；其余时候始终渲染最新 children
 *   （路由键变化带来的 key 变化能正常触发重新挂载，不会残留旧状态）
 * - 用 useLayoutEffect 在同一帧内开始，避免新内容先闪现一帧
 * - 过渡进行中再次切换路由不会被中断：到点时直接换成最新内容
 * - 尊重 prefers-reduced-motion：直接切换，不播放
 */

import { useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'

/** 单条色带的行程时长（与 CSS 保持一致）。 */
const RUN_MS = 760
/** 最上层色带完全盖住画面的时间窗约为 [115ms, 480ms]，在窗口中段换内容。 */
const SWAP_AT = 260

type Phase = 'idle' | 'run'

export function RouteTransition({
  routeKey,
  children,
}: {
  routeKey: string
  children: ReactNode
}) {
  const [phase, setPhase] = useState<Phase>('idle')
  const [holdOld, setHoldOld] = useState(false)

  const phaseRef = useRef<Phase>('idle')
  const shownKey = useRef(routeKey)
  const latestKey = useRef(routeKey)
  latestKey.current = routeKey
  const prevChildren = useRef<ReactNode>(children)
  const frozen = useRef<ReactNode>(children)
  const mounted = useRef(false)
  const swapTimer = useRef(0)
  const doneTimer = useRef(0)

  const applyPhase = (next: Phase) => {
    phaseRef.current = next
    setPhase(next)
  }

  useLayoutEffect(() => {
    if (!mounted.current) {
      mounted.current = true
      shownKey.current = routeKey
      return
    }

    // 过渡进行中：不打断，等这一段扫完再决定是否需要补一次
    if (phaseRef.current === 'run') return

    if (shownKey.current === routeKey) {
      setHoldOld(false)
      return
    }

    const reduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches

    if (reduced) {
      shownKey.current = routeKey
      setHoldOld(false)
      return
    }

    // 冻结当前显示的旧内容，扫过中点时再换成最新的新内容
    frozen.current = prevChildren.current
    setHoldOld(true)
    applyPhase('run')

    window.clearTimeout(swapTimer.current)
    window.clearTimeout(doneTimer.current)
    swapTimer.current = window.setTimeout(() => {
      shownKey.current = latestKey.current
      setHoldOld(false)
    }, SWAP_AT)
    doneTimer.current = window.setTimeout(() => applyPhase('idle'), RUN_MS + 140)
  }, [routeKey, phase])

  // 记录上一次渲染的内容，供下一次路由切换时冻结
  useLayoutEffect(() => {
    prevChildren.current = children
  })

  useLayoutEffect(
    () => () => {
      window.clearTimeout(swapTimer.current)
      window.clearTimeout(doneTimer.current)
    },
    [],
  )

  return (
    <>
      {holdOld ? frozen.current : children}
      {typeof document !== 'undefined' &&
        createPortal(
          <div className="wipe" data-phase={phase} aria-hidden="true">
            <span className="wipe__layer" />
            <span className="wipe__layer" />
            <span className="wipe__layer" />
          </div>,
          document.body,
        )}
    </>
  )
}
