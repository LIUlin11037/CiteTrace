import type { TaskStatus } from '../api/types'
import { Panel } from './Primitives'

type NodeState = 'done' | 'active' | 'pending' | 'error' | 'warn' | 'skipped'

export const PIPELINE_NODES = [
  { idx: '01', en: 'SUBMIT', cn: '提交课题' },
  { idx: '02', en: 'PLAN', cn: '生成计划' },
  { idx: '03', en: 'APPROVAL', cn: '等待审批' },
  { idx: '04', en: 'RESEARCH', cn: '并行取证' },
  { idx: '05', en: 'CRITIC', cn: '审校' },
  { idx: '06', en: 'WRITE', cn: '写作' },
  { idx: '07', en: 'DELIVER', cn: '交付报告' },
] as const

const STAGE_NODE: Record<string, number> = {
  planner: 1,
  researcher: 3,
  critic: 4,
  writer: 5,
}

export function computeNodes(
  status: TaskStatus | null,
  stage: string | null,
  branchCount: number,
): NodeState[] {
  if (!status) return PIPELINE_NODES.map(() => 'pending')

  if (status === 'completed') return PIPELINE_NODES.map(() => 'done')

  if (status === 'awaiting_approval') {
    return ['done', 'done', 'active', 'pending', 'pending', 'pending', 'pending']
  }

  if (status === 'stopped') {
    return ['done', 'done', 'warn', 'skipped', 'skipped', 'skipped', 'skipped']
  }

  const activeIndex = stage && stage in STAGE_NODE ? STAGE_NODE[stage] : branchCount > 0 ? 3 : 1

  return PIPELINE_NODES.map((_, index) => {
    if (index < activeIndex) return 'done'
    if (index === activeIndex) {
      if (status === 'failed') return 'error'
      if (status === 'interrupted' || status === 'waiting_model') return 'warn'
      return 'active'
    }
    return 'pending'
  })
}

export function Pipeline({
  status,
  stage,
  branchCount,
  rounds,
  evidenceTotal,
  selected,
  onSelect,
}: {
  status: TaskStatus | null
  stage: string | null
  branchCount: number
  rounds: number
  evidenceTotal: number
  /** 当前回看的阶段下标；null 表示未展开。 */
  selected?: number | null
  /** 已完成阶段可点击回看（只读）。 */
  onSelect?: (index: number) => void
}) {
  const nodes = computeNodes(status, stage, branchCount)

  return (
    <Panel
      index="P"
      title="执行流程"
      code="PIPELINE"
      bodyClass="panel-body--flush"
      actions={
        <>
          <span className="label">
            分支 <b style={{ color: 'var(--ink)' }}>{branchCount}</b>
          </span>
          <span className="label">
            轮次 <b style={{ color: 'var(--ink)' }}>{rounds}</b>
          </span>
          <span className="label">
            证据 <b style={{ color: 'var(--ink)' }}>{evidenceTotal}</b>
          </span>
          {rounds > 1 && (
            <span className="badge badge--amber" title="审校触发了补充取证">
              <span className="badge__dot" />
              补查 {rounds - 1} 轮
            </span>
          )}
          <span className="label">已完成阶段可点击回看</span>
        </>
      }
    >
      <div className="pipeline" role="group" aria-label="任务执行流程">
        {PIPELINE_NODES.map((node, index) => {
          const state = nodes[index]
          const reviewable = state === 'done' && !!onSelect
          return (
            <button
              type="button"
              className="pipe"
              key={node.idx}
              data-state={state}
              data-testid={`pipe-${index}`}
              disabled={!reviewable}
              aria-pressed={selected === index}
              title={reviewable ? `回看「${node.cn}」记录（只读）` : `「${node.cn}」尚未完成`}
              onClick={() => reviewable && onSelect(index)}
            >
              <span className="pipe__bar" />
              <span className="pipe__idx">{node.idx}</span>
              <span className="pipe__name">{node.en}</span>
              <span className="pipe__cn">{node.cn}</span>
              {reviewable && <span className="pipe__hint">回看</span>}
            </button>
          )
        })}
      </div>
    </Panel>
  )
}
