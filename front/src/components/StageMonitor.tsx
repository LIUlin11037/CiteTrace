/**
 * 运行监视：长任务等待期间的可感知反馈。
 *
 * 解决的问题：planner / researcher / critic / writer 运行期间主区域没有内容产出，
 * 用户容易误判为卡死。这里显式给出「当前阶段、已等待多久、分支完成度、
 * 最近一次事件距今多久、该阶段正在做什么」。
 *
 * 注意：SSE 节点事件不含子问题 ID，分支完成数来自定时轮询的任务快照。
 */

import { STAGE_LABEL, type TaskStatus } from '../api/types'
import type { ConnectionState } from '../state/taskController'
import { Notice, Panel } from './Primitives'

const STAGE_HINTS: Record<string, string[]> = {
  planner: ['读取课题与召回记忆', '拆解 1–8 个子问题', '为每个子问题写取证理由', '提交计划，等待人工审批'],
  researcher: ['各分支并行检索信源', '抽取并归并证据摘录', '登记已完成分支与证据数', '分支结束顺序可能交错'],
  critic: ['核对证据是否覆盖子问题', '判断是否需要补充取证', '必要时触发新一轮分支', '通过后进入写作'],
  writer: ['组织章节与结论', '写入脚注与参考来源', '流式输出到实时预览', '成稿后覆盖预览'],
}

const QUIET_THRESHOLD = 20_000

function formatElapsed(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000))
  const minutes = Math.floor(total / 60)
  const seconds = total % 60
  return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`
}

export function StageMonitor({
  status,
  stage,
  stageStartedAt,
  runStartedAt,
  lastEventAt,
  eventCount,
  connection,
  completedCount,
  planTotal,
  retryLeft,
  now,
  onRefresh,
}: {
  status: TaskStatus | null
  stage: string | null
  stageStartedAt: number
  runStartedAt: number
  lastEventAt: number
  eventCount: number
  connection: ConnectionState
  completedCount: number
  planTotal: number
  retryLeft: number | null
  now: number
  onRefresh: () => void
}) {
  const meta = stage ? STAGE_LABEL[stage] : undefined
  const hints = (stage && STAGE_HINTS[stage]) || ['等待后端事件…']
  const activeHint = Math.floor(now / 2400) % hints.length

  const sinceEvent = lastEventAt ? now - lastEventAt : 0
  const quiet = lastEventAt > 0 && sinceEvent > QUIET_THRESHOLD

  const ratio = planTotal > 0 ? Math.min(100, (completedCount / planTotal) * 100) : 100

  return (
    <Panel
      accent
      testId="stage-monitor"
      index="M"
      title="运行监视"
      code="MONITOR"
      actions={<span className="streamtag">{status === 'waiting_model' ? 'WAITING MODEL' : 'RUNNING'}</span>}
    >
      <div className="monitor">
        <div className="monitor__head">
          <div className="monitor__stage">
            <span className="monitor__cn">{meta?.cn ?? '执行中'}</span>
            <span className="monitor__en">{meta?.en ?? (stage ?? 'RUNNING')}</span>
          </div>
          <div className="monitor__timers">
            <div className="monitor__timer">
              <span className="label">阶段已运行</span>
              <b>{stageStartedAt ? formatElapsed(now - stageStartedAt) : '--:--'}</b>
            </div>
            <div className="monitor__timer">
              <span className="label">本轮总计</span>
              <b>{runStartedAt ? formatElapsed(now - runStartedAt) : '--:--'}</b>
            </div>
          </div>
        </div>

        <div className="meter meter--striped" role="progressbar" aria-valuemin={0} aria-valuemax={planTotal || 100} aria-valuenow={completedCount}>
          <div className="meter__fill" style={{ width: `${ratio}%` }} />
        </div>

        <div className="monitor__stats">
          <div>
            <span className="label">已完成分支</span>
            <b>
              {completedCount}
              {planTotal > 0 ? ` / ${planTotal}` : ''}
            </b>
          </div>
          <div>
            <span className="label">事件帧</span>
            <b>{eventCount}</b>
          </div>
          <div>
            <span className="label">最近事件</span>
            <b>{lastEventAt ? `${Math.round(sinceEvent / 1000)}s 前` : '—'}</b>
          </div>
          <div>
            <span className="label">连接</span>
            <b>{connection.toUpperCase()}</b>
          </div>
        </div>

        <ul className="monitor__hints">
          {hints.map((hint, index) => (
            <li key={hint} data-active={index === activeHint}>
              <span className="monitor__tick" />
              {hint}
            </li>
          ))}
        </ul>

        {status === 'waiting_model' && (
          <Notice tone="amber" tag="MODEL">
            后端正在等待模型连接自动重试（最多三次，退避 5 / 20 / 60 秒）。
            {retryLeft !== null && <> 剩余约 <b>{retryLeft}</b> 秒。</>}
          </Notice>
        )}

        {quiet && (
          <Notice tone="amber" tag="QUIET">
            <div className="row-between" style={{ gap: 10, flexWrap: 'wrap' }}>
              <span>
                已 {Math.round(sinceEvent / 1000)} 秒没有新事件。服务端空闲心跳约 15 秒，任务可能仍在执行。
              </span>
              <button type="button" className="btn btn--ghost btn--sm" onClick={onRefresh}>
                刷新快照
              </button>
            </div>
          </Notice>
        )}
      </div>
    </Panel>
  )
}
