import { useRef, useState } from 'react'
import type { ApiMode } from '../api'
import { SOURCE_MODE_LABEL, type SourceMode } from '../api/types'
import { KnowledgeBasePanel } from './KnowledgeBasePanel'
import { isApiError, toDisplayMessage } from '../api/errors'
import { countChars } from '../lib/format'
import { CopyButton, Icon, Notice, Panel } from './Primitives'

const SAMPLES = [
  '原神的文化影响力',
  'Agentic RAG 发展近况',
  'Compare BM25 and dense retrieval for technical documents',
  '固态电池量产化的技术瓶颈与时间表',
]

const FLOW = [
  { no: '01', name: 'Submit', cn: '提交课题', desc: 'POST /research，服务端分配 32 位十六进制 thread_id' },
  { no: '02', name: 'Plan', cn: '生成计划', desc: 'Planner 拆出 1–8 个子问题与理由' },
  { no: '03', name: 'Approve', cn: '等待审批', desc: '批准原计划 / 编辑后批准 / 拒绝' },
  { no: '04', name: 'Research', cn: '并行取证', desc: '多个分支并行，分支结束顺序交错' },
  { no: '05', name: 'Critic', cn: '审校', desc: '需要补查时回到取证，轮次 round > 0' },
  { no: '06', name: 'Write', cn: '写作', desc: '流式输出预览，可能缺来源或语法不完整' },
  { no: '07', name: 'Deliver', cn: '交付', desc: '成稿覆盖预览，可下载三种 Markdown' },
]

const DEV_COMMANDS = `Set-Location .\\deep-research
uv sync --extra serve
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
$env:DR_CHECKPOINT_BACKEND = "sqlite"
$env:DR_CHECKPOINT_DB_PATH = "checkpoints-frontend-dev.sqlite3"
$env:DR_ENABLE_LONG_TERM_MEMORY = "false"
uv run python -m deep_research.serve --port 8000`

export function HomeView({
  mode,
  defaultSourceMode,
  submitting,
  onSubmit,
  onOpenId,
}: {
  mode: ApiMode
  defaultSourceMode?: SourceMode
  submitting: boolean
  onSubmit: (topic: string, sourceMode?: SourceMode) => Promise<{ ok: boolean; error?: unknown }>
  onOpenId: (id: string) => boolean
}) {
  const [topic, setTopic] = useState('')
  const [sourceChoice, setSourceChoice] = useState<SourceMode>()
  const sourceMode = sourceChoice ?? defaultSourceMode
  const [error, setError] = useState<string | null>(null)
  const [uncertain, setUncertain] = useState(false)
  const [openId, setOpenId] = useState('')
  const areaRef = useRef<HTMLTextAreaElement>(null)

  const submit = async () => {
    const value = topic.trim()
    if (!value) {
      setError('课题不能为空，请填写要研究的问题')
      setUncertain(false)
      areaRef.current?.focus()
      return
    }
    setError(null)
    setUncertain(false)
    const result = await onSubmit(value, mode === 'live' ? sourceMode : undefined)
    if (result.ok) return

    const err = result.error
    const message = isApiError(err) && err.isValidation
      ? err.fieldMessage('topic') ?? err.displayMessage
      : toDisplayMessage(err)
    setError(message)
    // 结果不明的写请求：保留输入并给出明确的重试操作
    setUncertain(isApiError(err) && err.isUncertain)
  }

  return (
    <>
      <div className="hero">
        <Panel accent index="01" title="新建研究课题" code="POST /research">
          <h1 className="hero__title">
            把课题交给
            <br />
            <em>CiteTrace</em> 终端
          </h1>
          <p className="hero__lead">
            提交一个研究课题，服务端生成待审批的子问题计划。批准后并行取证、审校，最后产出带脚注的
            Markdown 报告。全流程使用同一个 thread_id，刷新页面也能凭 ID 恢复。
          </p>

          <form
            className="hero__form"
            onSubmit={(event) => {
              event.preventDefault()
              if (!submitting) void submit()
            }}
          >
            <div className="field">
              <div className="field__label">
                <label className="label" htmlFor="topic">
                  研究课题 · TOPIC
                </label>
                <span className="field__count">{String(countChars(topic)).padStart(3, '0')} 字</span>
              </div>
              <textarea
                id="topic"
                ref={areaRef}
                className="textarea"
                rows={4}
                placeholder="例如：Agentic RAG 的最新进展与工程落地现状"
                value={topic}
                aria-invalid={error ? 'true' : undefined}
                aria-describedby={error ? 'topic-error' : undefined}
                onChange={(event) => {
                  setTopic(event.target.value)
                  if (error) setError(null)
                }}
                onKeyDown={(event) => {
                  if ((event.metaKey || event.ctrlKey) && event.key === 'Enter' && !submitting) {
                    event.preventDefault()
                    void submit()
                  }
                }}
              />
              {error && (
                <span className="field__error" id="topic-error" role="alert">
                  {error}
                </span>
              )}
            </div>

            {mode === 'live' && (
              <fieldset className="research-sources" disabled={submitting}>
                <legend>取证范围</legend>
                <div className="research-sources__choices">
                  {(['online', 'offline'] as const).map((source) => (
                    <label key={source} className="research-source">
                      <input type="radio" name="source-mode" value={source}
                        checked={(sourceMode ?? 'online') === source}
                        onChange={() => {
                          setSourceChoice(source)
                          setError(null)
                        }} />
                      <span>
                        <strong>{SOURCE_MODE_LABEL[source]}</strong>
                        <small>{source === 'online' ? 'arXiv、GitHub 和普通网页' : '已入库的 PDF、Markdown 等文档'}</small>
                      </span>
                    </label>
                  ))}
                </div>
              </fieldset>
            )}

            <div className="chips" aria-label="示例课题">
              {SAMPLES.map((sample) => (
                <button
                  key={sample}
                  type="button"
                  className="chip"
                  onClick={() => {
                    setTopic(sample)
                    setError(null)
                    areaRef.current?.focus()
                  }}
                >
                  {sample}
                </button>
              ))}
            </div>

            {uncertain && (
              <Notice tone="amber" tag="RETRY">
                请求结果不明，首次请求可能已在后台创建任务。输入已保留，可直接重试；也可以先到左侧「最近会话」确认是否已生成任务。
              </Notice>
            )}

            <div className="row" style={{ gap: 12 }}>
              <button type="submit" className="btn btn--primary btn--lg" data-loading={submitting} disabled={submitting}>
                <Icon name="play" />
                开始研究
              </button>
              <span className="label" style={{ textTransform: 'none', letterSpacing: '0.04em' }}>
                Ctrl / ⌘ + Enter 提交
              </span>
            </div>
          </form>
        </Panel>

        <Panel index="02" title="研究流程" code="LIFECYCLE">
          <div className="flow">
            {FLOW.map((step) => (
              <div className="flow__step" key={step.no}>
                <span className="flow__no">{step.no}</span>
                <span>
                  <span className="flow__name">
                    {step.cn} <span className="label">{step.name}</span>
                  </span>
                  <span className="flow__desc" style={{ display: 'block' }}>
                    {step.desc}
                  </span>
                </span>
              </div>
            ))}
          </div>
        </Panel>
      </div>

      {mode === 'live' && sourceMode === 'offline' && <KnowledgeBasePanel />}

      <Panel index="03" title="联调信息" code="DEV">
        <div className="workgrid" style={{ gridTemplateColumns: 'minmax(0, 1.2fr) minmax(0, 0.8fr)' }}>
          <div className="col" style={{ gap: 8 }}>
            <div className="row-between">
              <span className="label">启动后端（PowerShell，仓库根目录执行）</span>
              <CopyButton value={DEV_COMMANDS} label="复制命令" />
            </div>
            <pre className="codeblock">{DEV_COMMANDS}</pre>
          </div>

          <div className="col" style={{ gap: 10 }}>
            <div className="kv">
              <span className="kv__k">当前数据源</span>
              <span className="kv__v">{mode === 'mock' ? '内置模拟后端' : '真实后端'}</span>
            </div>
            <div className="kv">
              <span className="kv__k">API 基址</span>
              <span className="kv__v">{mode === 'mock' ? '（浏览器内）' : '同源 /research'}</span>
            </div>
            <div className="kv">
              <span className="kv__k">代理目标</span>
              <span className="kv__v">127.0.0.1:8000</span>
            </div>

            <form
              className="field"
              onSubmit={(event) => {
                event.preventDefault()
                if (onOpenId(openId)) setOpenId('')
              }}
            >
              <label className="label" htmlFor="open-id">
                按 ID 打开任务 · THREAD_ID
              </label>
              <div className="row" style={{ gap: 8 }}>
                <input
                  id="open-id"
                  className="input mono"
                  style={{ fontSize: 12.5 }}
                  placeholder="32 位十六进制 thread_id"
                  value={openId}
                  onChange={(event) => setOpenId(event.target.value)}
                />
                <button type="submit" className="btn btn--sm" disabled={!openId.trim()}>
                  <Icon name="arrow" />
                  打开
                </button>
              </div>
              <span className="label" style={{ textTransform: 'none', letterSpacing: '0.04em', lineHeight: 1.5 }}>
                打开后先读取服务端快照，再决定订阅或续跑。
              </span>
            </form>

            <Notice tone={mode === 'mock' ? 'accent' : 'cyan'} tag={mode === 'mock' ? 'SIM' : 'LIVE'}>
              {mode === 'mock'
                ? '当前为模拟后端：SSE 帧格式、运行 ID 回放、状态机与三种下载均按文档实现，可在左下角切换场景演练验收项。'
                : '当前连接真实后端：开发服务器把 /research 与 /healthz 代理到 127.0.0.1:8000，客户端一律使用同源相对路径。'}
            </Notice>
          </div>
        </div>
      </Panel>
    </>
  )
}
