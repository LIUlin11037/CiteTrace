import { useEffect, useMemo, useState } from 'react'
import type { ResearchApi } from '../api'
import type { ResearchPlan } from '../api/types'
import { isActiveStatus, SOURCE_MODE_LABEL, STAGE_LABEL } from '../api/types'
import { useToast } from '../hooks/useToasts'
import { useNow } from '../hooks/useNow'
import { formatDateTime, shortId } from '../lib/format'
import { loadPlan } from '../lib/storage'
import { useTask } from '../state/useTask'
import { ApprovalPanel } from './ApprovalPanel'
import { EventLog } from './EventLog'
import { Pipeline } from './Pipeline'
import { StepReview } from './StepReview'
import { PreviewPanel } from './PreviewPanel'
import { ProgressPanel } from './ProgressPanel'
import { Badge, CopyButton, Icon, Modal, Notice, Panel, StatusBadge } from './Primitives'
import { ReportView } from './ReportView'
import { StageMonitor } from './StageMonitor'

export function TaskView({
  threadId,
  sessionName,
  api,
  onMissing,
  onDeleted,
  onTopic,
  onNew,
}: {
  threadId: string
  sessionName?: string
  api: ResearchApi
  onMissing: (id: string) => void
  onDeleted: (id: string) => void
  onTopic: (id: string, topic: string) => void
  onNew: () => void
}) {
  const toast = useToast()
  const now = useNow()
  const task = useTask(threadId, api, onMissing)
  const { state, status, interrupt, stage } = task
  const [confirmDelete, setConfirmDelete] = useState(false)
  // 流程回看：已完成的阶段可以点开，只读展示
  const [reviewStep, setReviewStep] = useState<number | null>(null)

  const snapshot = state.snapshot
  const idPrefix = `${threadId}-`
  const planRecord = useMemo(() => loadPlan<ResearchPlan>(threadId), [threadId, state.snapshotAt])

  useEffect(() => {
    if (snapshot?.topic) onTopic(threadId, snapshot.topic)
  }, [snapshot?.topic, threadId, onTopic])

  const completed = snapshot?.completed_questions ?? []
  const rounds = useMemo(() => new Set(completed.map((c) => c.round)).size, [completed])
  const evidenceTotal = useMemo(
    () => completed.reduce((sum, item) => sum + item.evidence_count, 0),
    [completed],
  )

  const retryLeft = state.retryAt ? Math.max(0, Math.ceil((state.retryAt - now) / 1000)) : null
  const isCompleted = status === 'completed'
  // 状态视图键：变化时整个主体区块重新挂载并播放过渡
  const viewKey =
    status === 'completed'
      ? 'report'
      : status === 'awaiting_approval'
        ? 'approval'
        : status === 'failed'
          ? 'failed'
          : status === 'interrupted'
            ? 'interrupted'
            : status === 'stopped'
              ? 'stopped'
              : 'run'
  const streaming = state.connection === 'open' && (status === 'running' || status === 'waiting_model')

  const shareUrl = `${window.location.origin}${window.location.pathname}#/task/${threadId}`

  const handleDelete = async () => {
    const ok = await task.remove()
    setConfirmDelete(false)
    if (ok) {
      toast.push('success', '任务已删除，本地索引与缓存已清理')
      onDeleted(threadId)
    }
  }

  if (state.missing) {
    return (
      <Panel index="!" title="任务不可用" code="HTTP 404">
        <div className="col" style={{ gap: 14 }}>
          <Notice tone="red" tag="404">
            {state.loadError ?? '任务不存在或已删除'}。它可能已被删除，或 ID 输入有误。
          </Notice>
          <div className="row">
            <button type="button" className="btn btn--primary" onClick={onNew}>
              <Icon name="arrow" />
              返回入口
            </button>
          </div>
        </div>
      </Panel>
    )
  }

  return (
    <>
      {/* —— 任务头 —— */}
      <Panel bodyClass="panel-body--flush">
        <div className="taskhead">
          <div>
            <div className="row" style={{ gap: 10, flexWrap: 'wrap' }}>
              <span className="label label-bright">TASK</span>
              <span className="label">{shortId(threadId, 10, 8)}</span>
              <StatusBadge status={status} />
              {snapshot?.source_mode && <Badge>{SOURCE_MODE_LABEL[snapshot.source_mode]}</Badge>}
              {stage && status !== 'awaiting_approval' && status !== 'completed' && status !== 'stopped' && (
                <Badge tone="cyan">
                  {STAGE_LABEL[stage]?.cn ?? stage} · {STAGE_LABEL[stage]?.en ?? stage.toUpperCase()}
                </Badge>
              )}
              {state.refreshing && <span className="spinner" aria-label="刷新中" />}
            </div>

            <h1 className="taskhead__topic">{sessionName || snapshot?.topic || '（读取课题中…）'}</h1>
            {sessionName && snapshot?.topic && sessionName !== snapshot.topic && (
              <p className="label">研究课题 {snapshot.topic}</p>
            )}

            <div className="taskhead__ids">
              <span className="label">THREAD_ID</span>
              <span className="mono" style={{ fontSize: 12, color: 'var(--ink-2)' }}>
                {threadId}
              </span>
              <CopyButton value={threadId} label="复制 ID" />
              <span className="label">
                快照 {state.snapshotAt ? formatDateTime(state.snapshotAt) : '—'}
              </span>
            </div>
          </div>

          <div className="taskhead__actions">
            <button
              type="button"
              className="btn btn--ghost btn--sm"
              onClick={() => void task.refresh()}
              disabled={state.refreshing}
            >
              <Icon name="refresh" />
              刷新快照
            </button>
            <CopyButton value={shareUrl} label="复制任务链接" />
            <button
              type="button"
              className="btn btn--danger btn--sm"
              onClick={() => setConfirmDelete(true)}
              disabled={!status || isActiveStatus(status) || state.pending !== null}
            >
              <Icon name="trash" />
              删除任务
            </button>
          </div>
        </div>

        <Pipeline
          status={status}
          stage={stage}
          branchCount={completed.length}
          rounds={rounds}
          evidenceTotal={evidenceTotal}
          selected={reviewStep}
          onSelect={(index) => setReviewStep((prev) => (prev === index ? null : index))}
        />
      </Panel>

      {reviewStep !== null && (
        <StepReview
          step={reviewStep}
          threadId={threadId}
          snapshot={snapshot}
          report={state.report}
          completed={completed}
          planRecord={planRecord}
          downloading={state.downloading}
          onDownload={(kind) => void task.download(kind)}
          onClose={() => setReviewStep(null)}
        />
      )}

      {/* —— 提示 —— */}
      {state.loadError && !state.missing && (
        <Notice tone="red" tag="ERROR">
          <div className="row-between">
            <span>读取任务状态失败：{state.loadError}</span>
            <button type="button" className="btn btn--ghost btn--sm" onClick={() => void task.refresh()}>
              <Icon name="refresh" />
              重试
            </button>
          </div>
        </Notice>
      )}

      {state.actionError && (
        <Notice tone="red" tag="ACTION">
          <div className="row-between">
            <span>{state.actionError}</span>
            <button type="button" className="btn btn--ghost btn--sm" onClick={task.clearActionError}>
              知道了
            </button>
          </div>
        </Notice>
      )}

      {state.connection === 'reconnecting' && (
        <Notice tone="amber" tag="SSE">
          事件流已断开，正在自动重连并按 Last-Event-ID 回放；预览暂时保留。
        </Notice>
      )}

      {/* —— 主体 —— */}
      <div className="stack swap" key={viewKey}>
      {isCompleted ? (
        <>
          <ReportView
            report={state.report}
            loading={state.reportLoading}
            error={state.reportError}
            idPrefix={idPrefix}
            downloading={state.downloading}
            onReload={() => void task.loadReport()}
            onDownload={(kind) => void task.download(kind)}
          />
          <div className="workgrid">
            <ProgressPanel completed={completed} />
            <EventLog
              events={state.events}
              eventCount={state.eventCount}
              connection={state.connection}
              gap={state.gap}
              onSimulateDrop={
                api.debug ? (mode) => api.debug?.dropConnection(threadId, mode) : undefined
              }
            />
          </div>
        </>
      ) : (
        <div className="workgrid">
          <div className="stack">
            {(status === 'running' || status === 'waiting_model') && (
              <StageMonitor
                status={status}
                stage={stage}
                stageStartedAt={state.stageStartedAt}
                runStartedAt={state.runStartedAt}
                lastEventAt={state.lastEventAt}
                eventCount={state.eventCount}
                connection={state.connection}
                completedCount={completed.length}
                planTotal={state.planTotal}
                retryLeft={retryLeft}
                now={now}
                onRefresh={() => void task.refresh()}
              />
            )}

            {status === 'awaiting_approval' && !interrupt && (
              <Panel index="?" title="等待审批" code="NO INTERRUPT">
                <div className="col" style={{ gap: 12 }}>
                  <Notice tone="amber" tag="EMPTY">
                    服务端快照显示任务处于等待审批状态，但没有返回审批内容（interrupt 为空）。可能是审批已在其他标签页处理，或检查点数据不完整。
                  </Notice>
                  <div className="row">
                    <button type="button" className="btn btn--primary" onClick={() => void task.refresh()}>
                      <Icon name="refresh" />
                      刷新快照
                    </button>
                  </div>
                </div>
              </Panel>
            )}

            {status === 'awaiting_approval' && interrupt ? (
              <ApprovalPanel
                threadId={threadId}
                interrupt={interrupt}
                pending={state.pending}
                onApprove={async (plan) => {
                  const ok = await task.approve(plan)
                  if (ok) toast.push('success', plan ? '已提交修改后的计划，研究继续' : '已批准原计划，研究继续')
                  return ok
                }}
                onReject={async () => {
                  const ok = await task.reject()
                  if (ok) toast.push('info', '已拒绝计划，本轮研究结束')
                  return ok
                }}
              />
            ) : null}

            {status === 'failed' && (
              <Panel index="!" title="执行失败" code="FAILED">
                <div className="col" style={{ gap: 12 }}>
                  <Notice tone="red" tag="ERROR">
                    {snapshot?.error ?? state.streamError ?? '任务执行出错，具体原因见事件流。'}
                  </Notice>
                  <div className="row" style={{ flexWrap: 'wrap', gap: 8 }}>
                    <button
                      type="button"
                      className="btn btn--primary"
                      data-loading={state.pending === 'continue'}
                      disabled={state.pending !== null || !snapshot?.stage}
                      onClick={async () => {
                        const ok = await task.continueRun()
                        if (ok) toast.push('success', '已从检查点继续执行')
                      }}
                    >
                      <Icon name="play" />
                      从检查点继续
                    </button>
                    <button type="button" className="btn btn--ghost" onClick={() => void task.refresh()}>
                      <Icon name="refresh" />
                      刷新快照
                    </button>
                    {!snapshot?.stage && (
                      <span className="label" style={{ textTransform: 'none', letterSpacing: '0.04em' }}>
                        快照未给出可续跑阶段，续跑请求可能被拒绝
                      </span>
                    )}
                  </div>
                </div>
              </Panel>
            )}

            {status === 'interrupted' && (
              <Panel index="!" title="任务已中断" code="INTERRUPTED">
                <div className="col" style={{ gap: 12 }}>
                  <Notice tone="amber" tag="CHECKPOINT">
                    检查点中存在待执行节点，但当前服务进程没有活动执行。可以从检查点继续，已完成的分支会保留。
                  </Notice>
                  <div className="row">
                    <button
                      type="button"
                      className="btn btn--primary"
                      data-loading={state.pending === 'continue'}
                      disabled={state.pending !== null}
                      onClick={async () => {
                        const ok = await task.continueRun()
                        if (ok) toast.push('success', '已从检查点继续执行')
                      }}
                    >
                      <Icon name="play" />
                      从检查点继续
                    </button>
                  </div>
                </div>
              </Panel>
            )}

            {status === 'stopped' && (
              <Panel index="■" title="本轮已结束" code="STOPPED">
                <div className="col" style={{ gap: 12 }}>
                  <Notice tone="" tag="STOPPED">
                    没有后续节点和报告（例如计划被拒绝）。再次研究请创建新任务。
                  </Notice>
                  <div className="row">
                    <button type="button" className="btn btn--primary" onClick={onNew}>
                      <Icon name="plus" />
                      新建研究
                    </button>
                  </div>
                </div>
              </Panel>
            )}

            {(status === 'running' ||
              status === 'waiting_model' ||
              status === null ||
              state.preview.trim().length > 0) &&
              status !== 'awaiting_approval' &&
              status !== 'stopped' && (
                <PreviewPanel
                  markdown={state.preview}
                  streaming={streaming}
                  isFinal={state.previewIsFinal}
                  gap={state.gap}
                  idPrefix={idPrefix}
                  stage={stage}
                />
              )}
          </div>

          <div className="stack">
            <ProgressPanel completed={completed} />
            <EventLog
              events={state.events}
              eventCount={state.eventCount}
              connection={state.connection}
              gap={state.gap}
              onSimulateDrop={
                api.debug ? (mode) => api.debug?.dropConnection(threadId, mode) : undefined
              }
            />
          </div>
        </div>
      )}
      </div>

      {confirmDelete && (
        <Modal
          title="删除任务"
          code="DELETE /research/{id}"
          onClose={() => setConfirmDelete(false)}
          footer={
            <>
              <button type="button" className="btn btn--ghost" onClick={() => setConfirmDelete(false)}>
                取消
              </button>
              <button
                type="button"
                className="btn btn--danger"
                data-loading={state.pending === 'delete'}
                onClick={() => void handleDelete()}
              >
                <Icon name="trash" />
                确认删除
              </button>
            </>
          }
        >
          <div className="col" style={{ gap: 10 }}>
            <p style={{ margin: 0 }}>
              将删除任务 <span className="mono">{shortId(threadId, 10, 8)}</span> 的检查点与内存中的事件，
              并清理本地索引、草稿和报告缓存。
            </p>
            <Notice tone="amber" tag="NOTE">
              活动任务删除会返回 409，需要等本轮执行结束。删除后原 ID 读取将返回 404。
            </Notice>
          </div>
        </Modal>
      )}
    </>
  )
}
