/**
 * Markdown 渲染：支持脚注、关闭原始 HTML、渲染后清洗。
 * 依据：前端文档 §5「报告、脚注与来源」。
 *
 * - `html: false` 关闭原始 HTML
 * - DOMPurify 清洗；外链仅接受合法 HTTP(S)，并加 rel="noopener noreferrer"
 * - 渲染器生成的站内脚注锚点保留；多份报告同屏时给脚注 DOM ID 加任务前缀
 */

import DOMPurify from 'dompurify'
import MarkdownIt from 'markdown-it'
import footnote from 'markdown-it-footnote'

const md = new MarkdownIt({
  html: false,
  linkify: true,
  breaks: false,
  typographer: false,
})

md.use(footnote)

// 后端按证据编号生成 [^n]，引用出现的顺序可能是 7、2、7。
// 索引、正文标记和回跳链接都用原始编号。
md.renderer.rules.footnote_anchor_name = (tokens, index) => {
  const { label, id } = tokens[index].meta
  return typeof label === 'string' && /^\d+$/.test(label) ? label : `auto-${id + 1}`
}
md.renderer.rules.footnote_caption = (tokens, index) =>
  `[${md.renderer.rules.footnote_anchor_name!(tokens, index, md.options, {}, md.renderer)}]`
const renderFootnoteOpen = md.renderer.rules.footnote_open!
md.renderer.rules.footnote_open = (tokens, index, options, env, renderer) => {
  const label: unknown = tokens[index].meta.label
  const html = renderFootnoteOpen(tokens, index, options, env, renderer)
  return typeof label === 'string' && /^\d+$/.test(label)
    ? html.replace('<li ', `<li value="${label}" `)
    : html
}

const ALLOWED_TAGS = [
  'p', 'br', 'hr', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
  'strong', 'em', 'del', 's', 'code', 'pre', 'blockquote',
  'ul', 'ol', 'li', 'table', 'thead', 'tbody', 'tr', 'th', 'td',
  'a', 'sup', 'sub', 'section', 'span', 'div', 'img',
]

const ALLOWED_ATTR = [
  'href', 'id', 'class', 'title', 'alt', 'src', 'colspan', 'rowspan',
  'target', 'rel', 'role', 'aria-label', 'aria-describedby', 'aria-hidden',
  'start', 'value', 'align',
]

let hookInstalled = false

function installHook(): void {
  if (hookInstalled) return
  hookInstalled = true

  DOMPurify.addHook('afterSanitizeAttributes', (node) => {
    const el = node as Element
    if (el.tagName === 'A') {
      const href = el.getAttribute('href') ?? ''
      if (href.startsWith('#')) {
        // 站内脚注锚点：保留，交给容器做平滑跳转
        el.removeAttribute('target')
        el.removeAttribute('rel')
      } else if (/^https?:\/\//i.test(href)) {
        el.setAttribute('target', '_blank')
        el.setAttribute('rel', 'noopener noreferrer')
      } else {
        el.removeAttribute('href')
      }
    }
    if (el.tagName === 'IMG') {
      const src = el.getAttribute('src') ?? ''
      if (!/^https?:\/\//i.test(src)) el.removeAttribute('src')
    }
  })
}

/** 给脚注相关 DOM ID / 锚点加任务前缀，避免多份报告同屏时互相命中。 */
function prefixFootnoteIds(html: string, prefix: string): string {
  if (!prefix) return html
  return html
    .replace(/id="(fn|fnref)/g, `id="${prefix}$1`)
    .replace(/href="#(fn|fnref)/g, `href="#${prefix}$1`)
    .replace(/aria-describedby="(fn|fnref)/g, `aria-describedby="${prefix}$1`)
}

export function renderMarkdown(source: string, idPrefix = ''): string {
  installHook()
  const raw = md.render(source ?? '')
  return DOMPurify.sanitize(prefixFootnoteIds(raw, idPrefix), {
    ALLOWED_TAGS,
    ALLOWED_ATTR,
    ALLOW_DATA_ATTR: false,
    ALLOW_ARIA_ATTR: true,
    FORBID_TAGS: ['style', 'script', 'iframe', 'object', 'embed', 'form', 'input', 'button'],
    FORBID_ATTR: ['style', 'onerror', 'onload', 'onclick'],
  })
}

/** 脚注编号 → 报告内脚注定义元素 ID。 */
export function footnoteAnchorId(prefix: string, number: string): string {
  return `${prefix}fn${number}`
}
