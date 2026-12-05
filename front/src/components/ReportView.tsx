import { useMemo, useRef, type MouseEvent } from 'react'
import type { DownloadKind } from '../api/http'
import type { ReportResponse, ReportSource, SourceLevel } from '../api/types'
import { jumpToAnchor } from '../lib/anchor'
import { countChars } from '../lib/format'
import { footnoteAnchorId, renderMarkdown } from '../lib/markdown'
import { Icon, Notice, Panel } from './Primitives'

const LEVEL_TONE: Record<SourceLevel, '' | 'cyan' | 'green' | 'violet'> = {
  arxiv: 'violet',
  github: 'green',
  web: 'cyan',
  kb: '',
}

const DOWNLOADS: Array<{ kind: DownloadKind; label: string; hint: string }> = [
  { kind: 'full', label: '完整报告', hint: '含脚注与参考来源' },
  { kind: 'evidence', label: '引用核查材料', hint: '按脚注汇集出处与摘录' },
  { kind: 'clean', label: '去脚注正文', hint: '适合直接引用' },
]

export function ReportView({
  report,
  loading,
  error,
  idPrefix,
  downloading,
  onReload,
  onDownload,
}: {
  report: ReportResponse | null
  loading: boolean
  error: string | null
  idPrefix: string
  downloading: DownloadKind | null
  onReload: () => void
  onDownload: (kind: DownloadKind) => void
}) {
  const containerRef = useRef<HTMLDivElement>(null)
  const html = useMemo(
    () => (report ? renderMarkdown(report.report, idPrefix) : ''),
    [report, idPrefix],
  )

  const onClick = (event: MouseEvent<HTMLDivElement>) => {
    const anchor = (event.target as HTMLElement).closest('a')
    if (!anchor) return
    const href = anchor.getAttribute('href')
    if (!href || !href.startsWith('#')) return
    // 站内脚注锚点：自行处理，避免与 hash 路由冲突
    event.preventDefault()
    jumpToAnchor(containerRef.current, href.slice(1))
  }

  const jumpToSource = (source: ReportSource) => {
    jumpToAnchor(containerRef.current, footnoteAnchorId(idPrefix, source.number))
  }

  const sources = useMemo(
    () =>
      report
        ? [...report.sources].sort((a, b) => Number(a.number) - Number(b.number))
        : [],
    [report],
  )

  return (
    <div className="reportgrid">
      <Panel
        accent
        testId="report-panel"
        index="R"
        title="研究报告"
        code="GET /report"
        actions={
          report ? (
            <>
              <span className="label">
                正文 <b style={{ color: 'var(--ink)' }}>{countChars(report.report)}</b> 字
              </span>
              <span className="label">
                来源 <b style={{ color: 'var(--ink)' }}>{report.sources.length}</b>
              </span>
            </>
          ) : undefined
        }
      >
        <div className="col" style={{ gap: 12 }}>
          <div className="row" style={{ flexWrap: 'wrap', gap: 8 }}>
            {DOWNLOADS.map((item) => (
              <button
                key={item.kind}
                type="button"
                className={`btn btn--sm${item.kind === 'full' ? ' btn--primary' : ''}`}
                data-loading={downloading === item.kind}
                disabled={!report || downloading !== null}
                onClick={() => onDownload(item.kind)}
                title={item.hint}
              >
                <Icon name="download" />
                {item.label}
              </button>
            ))}
            {loading && <span className="spinner" aria-label="读取报告中" />}
          </div>

          {error && (
            <Notice tone="red" tag="ERROR">
              <div className="row-between">
                <span>{error}</span>
                <button type="button" className="btn btn--ghost btn--sm" onClick={onReload}>
                  <Icon name="refresh" />
                  重试
                </button>
              </div>
            </Notice>
          )}

          {report ? (
            <div
              className="preview"
              style={{ maxHeight: 'none' }}
              ref={containerRef}
              onClick={onClick}
            >
              <div className="md" dangerouslySetInnerHTML={{ __html: html }} />
            </div>
          ) : (
            !loading && (
              <div className="empty">
                <div className="empty__title">报告尚未就绪</div>
                <div>任务完成后可在此读取成稿，并下载三种 Markdown 文件。</div>
              </div>
            )
          )}

          {report && (
            <Notice tone="green" tag="FINAL">
              成稿已覆盖实时预览。正文中的脚注标记可点击跳转与回跳；外链在新标签页打开。
            </Notice>
          )}
        </div>
      </Panel>

      <Panel index="S" title="引用索引" code="SOURCES" bodyClass="panel-body--flush">
        <p className="source__scope" style={{ padding: '10px 16px 0', margin: 0 }}>
          普通网页提供页面级出处。arXiv 和 GitHub 支持论文编号、仓库和文件等更细的定位。
        </p>
        {sources.length === 0 ? (
          <div style={{ padding: 16 }}>
            <Notice tone="amber" tag="EMPTY">
              没有结构化来源信息。仍可使用报告自身的脚注内容；旧报告或证据未匹配时会出现这种情况。
            </Notice>
          </div>
        ) : (
          <div className="sources">
            {sources.map((source, index) => (
              <div className="source" key={`${source.number}-${index}`}>
                <button
                  type="button"
                  className="source__no"
                  style={{ textAlign: 'left' }}
                  onClick={() => jumpToSource(source)}
                  title="跳转到报告中的脚注定义"
                  aria-label={`跳转到脚注 ${source.number}`}
                >
                  {source.number}
                </button>
                <div>
                  <div className="row" style={{ gap: 6, marginBottom: 3 }}>
                    <span className={`badge badge--${LEVEL_TONE[source.level] ?? ''}`} style={{ height: 19 }}>
                      {source.level}
                    </span>
                    <span className="source__label">{source.label}</span>
                  </div>
                  <div className="source__loc">{source.locator}</div>
                  {source.scope && <div className="source__scope">{source.scope}</div>}
                  {source.url ? (
                    <a
                      className="source__loc"
                      href={source.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      style={{ display: 'inline-flex', alignItems: 'center', gap: 4, marginTop: 4 }}
                    >
                      <Icon name="link" size={12} />
                      打开来源
                    </a>
                  ) : (
                    <div className="source__scope">本地来源，无预览链接</div>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </Panel>
    </div>
  )
}
