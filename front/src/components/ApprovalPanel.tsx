import { useEffect, useMemo, useState } from 'react'
import type { ApprovalInterrupt, ResearchPlan, SubQuestion } from '../api/types'
import type { PendingAction } from '../state/taskController'
import { clearDraft, loadDraft, saveDraft } from '../lib/storage'
import { Icon, Notice, Panel } from './Primitives'

const MIN_ITEMS = 1
const MAX_ITEMS = 8

type ItemErrors = Record<string, { question?: string; rationale?: string; id?: string }>

function nextId(items: SubQuestion[]): string {
  const used = new Set(items.map((item) => item.id))
  let n = 1
  while (used.has(`sq${n}`)) n += 1
  return `sq${n}`
}

function validate(plan: ResearchPlan): {
  topic?: string
  count?: string
  items: ItemErrors
} {
  const errors: ItemErrors = {}
  let topic: string | undefined
  let count: string | undefined

  if (!plan.topic.trim()) topic = '计划标题不能为空'

  if (plan.sub_questions.length < MIN_ITEMS || plan.sub_questions.length > MAX_ITEMS) {
    count = `子问题数量需在 ${MIN_ITEMS}–${MAX_ITEMS} 之间`
  }

  plan.sub_questions.forEach((item, index) => {
    const entry: { question?: string; rationale?: string; id?: string } = {}
    if (!item.id.trim()) entry.id = '缺少 ID'
    if (!item.question.trim()) entry.question = '子问题不能为空'
    if (!item.rationale.trim()) entry.rationale = '理由不能为空'
    if (Object.keys(entry).length) errors[index] = entry
  })

  return { topic, count, items: errors }
}

export function ApprovalPanel({
  threadId,
  interrupt,
  pending,
  onApprove,
  onReject,
}: {
  threadId: string
  interrupt: ApprovalInterrupt
  pending: PendingAction
  onApprove: (plan: ResearchPlan | null) => Promise<boolean>
  onReject: () => Promise<boolean>
}) {
  const serverPlan = interrupt.plan
  // 快照每次刷新都会给出新的对象引用，这里按内容判断是否需要重新对齐
  const serverKey = useMemo(() => (serverPlan ? JSON.stringify(serverPlan) : 'null'), [serverPlan])
  const [draft, setDraft] = useState<ResearchPlan | null>(serverPlan)
  const [dirty, setDirty] = useState(false)
  const [restored, setRestored] = useState(false)
  const [confirmReject, setConfirmReject] = useState(false)
  const [showErrors, setShowErrors] = useState(false)
  // 首次挂载或服务端计划内容变化时对齐：优先恢复本地草稿（刷新或换标签页后继续编辑）
  useEffect(() => {
    const stored = loadDraft<ResearchPlan>(threadId)
    if (stored && stored.dirty) {
      setDraft(stored.plan)
      setDirty(true)
      setRestored(true)
    } else {
      setDraft(serverPlan)
      setDirty(false)
      setRestored(false)
    }
    setConfirmReject(false)
    setShowErrors(false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [threadId, serverKey])

  const problems = useMemo(() => (draft ? validate(draft) : null), [draft])
  const valid = !problems || (!problems.topic && !problems.count && Object.keys(problems.items).length === 0)

  const update = (next: ResearchPlan) => {
    setDraft(next)
    setDirty(true)
    setRestored(false)
    saveDraft(threadId, next, true)
  }

  const updateItem = (index: number, patch: Partial<SubQuestion>) => {
    if (!draft) return
    const items = draft.sub_questions.map((item, i) => (i === index ? { ...item, ...patch } : item))
    update({ ...draft, sub_questions: items })
  }

  const addItem = () => {
    if (!draft || draft.sub_questions.length >= MAX_ITEMS) return
    const items = [
      ...draft.sub_questions,
      { id: nextId(draft.sub_questions), question: '', rationale: '' },
    ]
    update({ ...draft, sub_questions: items })
  }

  const removeItem = (index: number) => {
    if (!draft || draft.sub_questions.length <= MIN_ITEMS) return
    update({ ...draft, sub_questions: draft.sub_questions.filter((_, i) => i !== index) })
  }

  const move = (index: number, delta: number) => {
    if (!draft) return
    const target = index + delta
    if (target < 0 || target >= draft.sub_questions.length) return
    const items = [...draft.sub_questions]
    const [moved] = items.splice(index, 1)
    items.splice(target, 0, moved)
    update({ ...draft, sub_questions: items })
  }

  const reset = () => {
    setDraft(serverPlan)
    setDirty(false)
    setRestored(false)
    setShowErrors(false)
    clearDraft(threadId)
  }

  const submitApprove = async () => {
    if (!dirty) {
      await onApprove(null)
      return
    }
    if (!draft) return
    if (!valid) {
      setShowErrors(true)
      return
    }
    await onApprove({
      topic: draft.topic.trim(),
      sub_questions: draft.sub_questions.map((item) => ({
        id: item.id.trim(),
        question: item.question.trim(),
        rationale: item.rationale.trim(),
      })),
    })
  }

  const busy = pending === 'approve' || pending === 'reject'

  return (
    <Panel
      accent
      testId="approval-panel"
      index="A"
      title="计划审批"
      code="AWAITING APPROVAL"
      actions={
        <span className="label">
          SUB-QUESTIONS{' '}
          <b style={{ color: 'var(--accent)' }}>
            {String(draft?.sub_questions.length ?? 0).padStart(2, '0')}/{MAX_ITEMS}
          </b>
        </span>
      }
    >
      <div className="col" style={{ gap: 14 }}>
        <div className="decisionbar">
          <button
            type="button"
            className="btn btn--primary"
            data-loading={pending === 'approve'}
            disabled={busy}
            onClick={() => void submitApprove()}
          >
            <Icon name="check" />
            {dirty ? '提交修改并批准' : '批准原计划'}
          </button>

          {confirmReject ? (
            <>
              <button
                type="button"
                className="btn btn--danger"
                data-loading={pending === 'reject'}
                disabled={busy}
                onClick={() => void onReject()}
              >
                <Icon name="x" />
                确认拒绝，本轮结束
              </button>
              <button type="button" className="btn btn--ghost" disabled={busy} onClick={() => setConfirmReject(false)}>
                取消
              </button>
            </>
          ) : (
            <button type="button" className="btn btn--danger" disabled={busy} onClick={() => setConfirmReject(true)}>
              <Icon name="x" />
              拒绝计划
            </button>
          )}

          <span
            className="label"
            style={{ marginLeft: 'auto', textTransform: 'none', letterSpacing: '0.04em' }}
          >
            {dirty ? '已修改 · 提交时发送完整计划' : '批准后使用同一 thread_id 继续研究'}
          </span>
        </div>
        {interrupt.hint && <Notice tone="accent" tag="HINT">{interrupt.hint}</Notice>}

        {restored && (
          <Notice tone="cyan" tag="DRAFT">
            已恢复本地草稿（刷新或换标签页前的编辑内容）。可继续编辑，或还原为服务端计划。
          </Notice>
        )}

        {interrupt.recalled_memories.length > 0 && (
          <div className="col" style={{ gap: 6 }}>
            <span className="label">RECALLED MEMORIES · 召回记忆</span>
            <ul style={{ margin: 0, paddingLeft: 18, color: 'var(--ink-2)', fontSize: 13 }}>
              {interrupt.recalled_memories.map((memory, index) => (
                <li key={index} style={{ margin: '3px 0' }}>
                  {memory}
                </li>
              ))}
            </ul>
          </div>
        )}

        {!draft ? (
          <Notice tone="amber" tag="NO PLAN">
            服务端没有提供可编辑的计划内容，只能批准或拒绝本轮研究。
          </Notice>
        ) : (
          <>
            <div className="field">
              <div className="field__label">
                <label className="label" htmlFor="plan-topic">
                  计划标题 · PLAN TOPIC
                </label>
                <span className="field__count">修改不会改变任务顶层课题</span>
              </div>
              <input
                id="plan-topic"
                className="input"
                value={draft.topic}
                aria-invalid={showErrors && problems?.topic ? 'true' : undefined}
                onChange={(event) => update({ ...draft, topic: event.target.value })}
              />
              {showErrors && problems?.topic && <span className="field__error">{problems.topic}</span>}
            </div>

            <div className="planlist">
              {draft.sub_questions.map((item, index) => {
                const itemError = showErrors ? problems?.items[index] : undefined
                return (
                  <div className="planitem" key={`${item.id}-${index}`}>
                    <div className="planitem__head">
                      <span className="planitem__no">{String(index + 1).padStart(2, '0')}</span>
                      <span className="planitem__id" title="子问题 ID（保留原 ID，新增项分配唯一 ID）">
                        {item.id || '—'}
                      </span>
                      <div className="planitem__tools">
                        <button
                          type="button"
                          className="iconbtn"
                          onClick={() => move(index, -1)}
                          disabled={index === 0}
                          aria-label={`上移子问题 ${index + 1}`}
                          title="上移"
                        >
                          <Icon name="up" />
                        </button>
                        <button
                          type="button"
                          className="iconbtn"
                          onClick={() => move(index, 1)}
                          disabled={index === draft.sub_questions.length - 1}
                          aria-label={`下移子问题 ${index + 1}`}
                          title="下移"
                        >
                          <Icon name="down" />
                        </button>
                        <button
                          type="button"
                          className="iconbtn iconbtn--danger"
                          onClick={() => removeItem(index)}
                          disabled={draft.sub_questions.length <= MIN_ITEMS}
                          aria-label={`删除子问题 ${index + 1}`}
                          title="删除"
                        >
                          <Icon name="trash" />
                        </button>
                      </div>
                    </div>

                    <div className="planitem__grid">
                      <div className="field">
                        <div className="field__label">
                          <label className="label" htmlFor={`q-${index}`}>
                            子问题 · QUESTION
                          </label>
                        </div>
                        <textarea
                          id={`q-${index}`}
                          className="textarea"
                          rows={2}
                          style={{ minHeight: 54 }}
                          value={item.question}
                          aria-invalid={itemError?.question ? 'true' : undefined}
                          onChange={(event) => updateItem(index, { question: event.target.value })}
                        />
                        {itemError?.question && <span className="field__error">{itemError.question}</span>}
                      </div>

                      <div className="field">
                        <div className="field__label">
                          <label className="label" htmlFor={`r-${index}`}>
                            取证理由 · RATIONALE
                          </label>
                        </div>
                        <textarea
                          id={`r-${index}`}
                          className="textarea planitem__rationale"
                          rows={2}
                          style={{ minHeight: 50 }}
                          value={item.rationale}
                          aria-invalid={itemError?.rationale ? 'true' : undefined}
                          onChange={(event) => updateItem(index, { rationale: event.target.value })}
                        />
                        {itemError?.rationale && (
                          <span className="field__error">{itemError.rationale}</span>
                        )}
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>

            {showErrors && problems?.count && <span className="field__error">{problems.count}</span>}

            <div className="row" style={{ flexWrap: 'wrap', gap: 8 }}>
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                onClick={addItem}
                disabled={draft.sub_questions.length >= MAX_ITEMS}
              >
                <Icon name="plus" />
                新增子问题
              </button>
              {dirty && (
                <button type="button" className="btn btn--ghost btn--sm" onClick={reset} disabled={busy}>
                  <Icon name="refresh" />
                  还原服务端计划
                </button>
              )}
            </div>
          </>
        )}

      </div>
    </Panel>
  )
}
