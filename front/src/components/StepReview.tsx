/**
 * 流程回看（只读）。
 *
 * 已完成的阶段可以点开回看当时的记录，但不能修改：
 * - 计划内容来自本地快照 —— 服务端只在 awaiting_approval 时返回 interrupt，
 *   审批通过后不再返回计划，也没有查询接口（文档 §2、§3）
 * - 取证/审校/写作/交付的记录来自任务快照与已读取的报告
 */

import type { DownloadKind } from '../api/http'
import type {
  CompletedQuestion,
  ReportResponse,
  ResearchPlan,
  TaskSnapshot,
} from '../api/types'
import { STATUS_LABEL } from '../api/types'
import { countChars, formatDateTime } from '../lib/format'
import type { PlanDecision } from '../lib/storage'
import { PIPELINE_NODES } from './Pipeline'
import { Icon, Notice, Panel } from './Primitives'
import { RoundList } from './ProgressPanel'

const DECISION_LABEL: Record<PlanDecision, { text: string; tone: '' | 'green' | 'amber' | 'accent' }> = {
  pending: { text: '尚未审批', tone: 'amber' },
  approved: { text: '已批准原计划', tone: 'green' },
  edited: { text: '编辑后批准', tone: 'accent' },
  rejected: { text: '已拒绝', tone: 'amber' },
}

function PlanView({ plan }: { plan: ResearchPlan }) {
  return (
    <div className="planview">
      <div className="kv">
        <span className="kv__k">计划标题</span>
        <span className="kv__v">{plan.topic}</span>
      </div>
      {plan.sub_questions.map((item, index) => (
        <div className="planview__item" key={`${item.id}-${index}`}>
          <div className="planview__head">
            <span className="planitem__no">{String(index + 1).padStart(2, '0')}</span>
            <span className="planitem__id">{item.id}</span>
          </div>
          <div className="planview__q">{item.question}</div>
          {item.rationale && <div className="planview__r">{item.rationale}</div>}
        </div>
      ))}
    </div>
  )
}

export function StepReview({
  step,
  threadId,
  snapshot,
  report,
  completed,
  planRecord,
  downloading,
  onDownload,
  onClose,
}: {
  step: number
  threadId: string
  snapshot: TaskSnapshot | null
  report: ReportResponse | null
  completed: CompletedQuestion[]
  planRecord: { plan: ResearchPlan; decision: PlanDecision; at: number } | null
  downloading: DownloadKind | null
  onDownload: (kind: DownloadKind) => void
  onClose: () => void
}) {
  const node = PIPELINE_NODES[step]
  const rounds = new Set(completed.map((c) => c.round)).size
  const evidenceTotal = completed.reduce((sum, c) => sum + c.evidence_count, 0)
  const zeroBranches = completed.filter((c) => c.evidence_count === 0).length
  const decision = planRecord ? DECISION_LABEL[planRecord.decision] : null

  return (
    <Panel
      testId="step-review"
      index="R"
      title={`回看 · ${node.en}`}
      code={node.cn}
      actions={
        <>
          <span className="badge">只读</span>
          <button type="button" className="btn btn--ghost btn--sm" onClick={onClose}>
            <Icon name="x" />
            收起
          </button>
        </>
      }
    >
      {step === 0 && (
        <div className="reviewgrid">
          <div className="kv">
            <span className="kv__k">课题</span>
            <span className="kv__v">{snapshot?.topic ?? '—'}</span>
          </div>
          <div className="kv">
            <span className="kv__k">thread_id</span>
            <span className="kv__v">{threadId}</span>
          </div>
          <div className="kv">
            <span className="kv__k">当前状态</span>
            <span className="kv__v">
              {snapshot ? `${STATUS_LABEL[snapshot.status].cn} · ${STATUS_LABEL[snapshot.status].en}` : '—'}
            </span>
          </div>
        </div>
      )}

      {(step === 1 || step === 2) && (
        <div className="col" style={{ gap: 14 }}>
          {planRecord ? (
            <>
              <div className="row" style={{ flexWrap: 'wrap', gap: 10 }}>
                {decision && (
                  <span className={`badge badge--${decision.tone}`}>
                    <span className="badge__dot" />
                    {decision.text}
                  </span>
                )}
                <span className="label">
                  记录于 {planRecord.at ? formatDateTime(planRecord.at) : '—'}
                </span>
                <span className="label">{planRecord.plan.sub_questions.length} 个子问题</span>
              </div>
              <PlanView plan={planRecord.plan} />
              <Notice tone="" tag="NOTE">
                这是审批时保存在本机的计划快照。服务端在审批通过后不再返回计划内容，因此换浏览器或换设备打开同一任务时看不到这份记录。
              </Notice>
            </>
          ) : (
            <div className="empty">
              <div className="empty__title">
                <Icon name="doc" size={18} /> 本地没有该阶段记录
              </div>
              <div>
                计划快照在等待审批时保存；如果你是在其他浏览器或设备上打开的这个任务，这里会是空的。
              </div>
            </div>
          )}
        </div>
      )}

      {step === 3 && (
        <div className="col" style={{ gap: 14 }}>
          <div className="reviewgrid">
            <div className="kv">
              <span className="kv__k">已完成分支</span>
              <span className="kv__v">{completed.length}</span>
            </div>
            <div className="kv">
              <span className="kv__k">累计证据</span>
              <span className="kv__v">{evidenceTotal}</span>
            </div>
            <div className="kv">
              <span className="kv__k">零证据分支</span>
              <span className="kv__v">{zeroBranches}</span>
            </div>
          </div>
          <RoundList completed={completed} />
        </div>
      )}

      {step === 4 && (
        <div className="col" style={{ gap: 14 }}>
          <div className="reviewgrid">
            <div className="kv">
              <span className="kv__k">取证轮次</span>
              <span className="kv__v">{rounds}</span>
            </div>
            <div className="kv">
              <span className="kv__k">审校补查</span>
              <span className="kv__v">{rounds > 1 ? `${rounds - 1} 轮` : '无'}</span>
            </div>
            <div className="kv">
              <span className="kv__k">零证据分支</span>
              <span className="kv__v">{zeroBranches}</span>
            </div>
          </div>
          <Notice tone={rounds > 1 ? 'amber' : ''} tag="CRITIC">
            {rounds > 1
              ? `审校判定证据不足，触发了 ${rounds - 1} 轮补充取证；补查分支的 round 大于 0。`
              : '审校认为现有证据已覆盖全部子问题，直接进入写作。'}
          </Notice>
        </div>
      )}

      {step === 5 && (
        <div className="reviewgrid">
          <div className="kv">
            <span className="kv__k">成稿字数</span>
            <span className="kv__v">{report ? countChars(report.report) : '—'}</span>
          </div>
          <div className="kv">
            <span className="kv__k">结构化来源</span>
            <span className="kv__v">{report ? report.sources.length : '—'}</span>
          </div>
          <div className="kv">
            <span className="kv__k">说明</span>
            <span className="kv__v">成稿已覆盖实时预览</span>
          </div>
        </div>
      )}

      {step === 6 && (
        <div className="col" style={{ gap: 12 }}>
          <Notice tone="green" tag="DELIVER">
            报告已保存，可读取成稿并下载三种 Markdown 文件。
          </Notice>
          <div className="row" style={{ flexWrap: 'wrap', gap: 8 }}>
            {(
              [
                ['full', '完整报告', '含脚注与参考来源'],
                ['evidence', '引用核查材料', '按脚注汇集出处与摘录'],
                ['clean', '去脚注正文', '适合直接引用'],
              ] as const
            ).map(([kind, label, hint]) => (
              <button
                key={kind}
                type="button"
                className={`btn btn--sm${kind === 'full' ? ' btn--primary' : ''}`}
                data-loading={downloading === kind}
                disabled={!report || downloading !== null}
                title={hint}
                onClick={() => onDownload(kind)}
              >
                <Icon name="download" />
                {label}
              </button>
            ))}
          </div>
        </div>
      )}
    </Panel>
  )
}
