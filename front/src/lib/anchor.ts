/** 在报告容器内跳转锚点：高亮 + 移动焦点，保持键盘可达。 */
export function jumpToAnchor(container: HTMLElement | null, id: string): boolean {
  if (!container || !id) return false
  let target: HTMLElement | null = null
  try {
    target = container.querySelector<HTMLElement>(`#${CSS.escape(id)}`)
  } catch {
    return false
  }
  if (!target) return false

  target.scrollIntoView({ behavior: 'smooth', block: 'center' })
  target.classList.remove('cite-flash')
  // 强制重排以便重新触发动画
  void target.offsetWidth
  target.classList.add('cite-flash')
  if (!target.hasAttribute('tabindex')) target.setAttribute('tabindex', '-1')
  target.focus({ preventScroll: true })
  return true
}
