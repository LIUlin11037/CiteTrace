import { useMemo } from 'react'
import { renderMarkdown } from '../lib/markdown'
import { Icon, Notice, Panel } from './Primitives'

const PLACEHOLDER: Record<string, { title: string; desc: string }> = {
  planner: {
    title: 'Planner 正在生成计划',
    desc: '正在拆解课题、写出子问题与取证理由。计划生成后会进入人工审批。',
  },
  researcher: {
    title: '并行取证进行中',
    desc: '各分支并行检索证据，完成的分支会登记到「取证进度」面板；此阶段还没有可预览的正文。',
  },
  critic: {
    title: 'Critic 正在审校',
    desc: '正在核对证据覆盖度，必要时触发补充取证，通过后进入写作。',
  },
  writer: {
    title: '等待写作输出',
    desc: '写作节点开始输出后，成稿片段会在这里逐字显示。',
  },
}

export function PreviewPanel({
  markdown,
  streaming,
  isFinal,
  gap,
  idPrefix,
  stage,
}: {
  markdown: string
  streaming: boolean
  isFinal: boolean
  gap: boolean
  idPrefix: string
  stage: string | null
}) {
  const html = useMemo(() => renderMarkdown(markdown, idPrefix), [markdown, idPrefix])
  const hasContent = markdown.trim().length > 0
  const placeholder = PLACEHOLDER[stage ?? ''] ?? {
    title: '暂无预览内容',
    desc: '任务进入写作阶段后，成稿片段会在这里逐字显示。',
  }

  return (
    <Panel
      testId="preview-panel"
      index="W"
      title="实时预览"
      code="WRITER STREAM"
      actions={
        streaming ? (
          <span className="streamtag">STREAMING · {stage ?? 'writer'}</span>
        ) : isFinal ? (
          <span className="label label-bright">FINAL</span>
        ) : (
          <span className="label">IDLE</span>
        )
      }
    >
      <div className="col" style={{ gap: 12 }}>
        {gap && (
          <Notice tone="amber" tag="GAP">
            检测到同一运行内的序号跳跃，预览可能缺少片段。最终内容以报告为准。
          </Notice>
        )}

        {hasContent && !isFinal && (
          <Notice tone="" tag="PREVIEW">
            预览来自写作节点的流式片段，可能缺少参考来源、Markdown 语法不完整，或在模型重试后重新生成。
          </Notice>
        )}

        {hasContent ? (
          <div className="preview">
            <div className="md" dangerouslySetInnerHTML={{ __html: html }} />
            {streaming && <span className="preview__cursor" aria-hidden="true" />}
          </div>
        ) : (
          <div className="col" style={{ gap: 14 }}>
            <div className="empty">
              <div className="empty__title">
                <Icon name={stage === 'writer' ? 'doc' : 'layers'} size={18} /> {placeholder.title}
              </div>
              <div>{placeholder.desc}</div>
            </div>
            {streaming && (
              <div className="skeleton" aria-hidden="true">
                <i />
                <i />
                <i />
                <i />
                <i />
                <i />
              </div>
            )}
          </div>
        )}
      </div>
    </Panel>
  )
}
