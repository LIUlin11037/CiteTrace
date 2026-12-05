import { useMemo } from 'react'
import type { CompletedQuestion } from '../api/types'
import { Badge, Icon, Panel } from './Primitives'

type RoundGroup = {
  round: number
  items: Array<{ key: string; item: CompletedQuestion }>
}

function groupByRound(list: CompletedQuestion[]): RoundGroup[] {
  const map = new Map<number, RoundGroup>()
  list.forEach((item, index) => {
    // round 与 id 联合使用，并容忍重复 ID
    const key = `${item.round}:${item.id}:${index}`
    const group = map.get(item.round) ?? { round: item.round, items: [] }
    group.items.push({ key, item })
    map.set(item.round, group)
  })
  return [...map.values()].sort((a, b) => a.round - b.round)
}

/** 按轮次分组的已完成分支列表（进度面板与流程回看共用）。 */
export function RoundList({ completed }: { completed: CompletedQuestion[] }) {
  const groups = useMemo(() => groupByRound(completed), [completed])

  if (groups.length === 0) {
    return (
      <div className="empty">
        <div className="empty__title">
          <Icon name="layers" size={18} /> 尚无已完成分支
        </div>
        <div>并行取证开始后，每完成一个子问题就在这里登记一条记录。</div>
      </div>
    )
  }

  return (
    <div>
      {groups.map((group) => (
        <div className="round" key={group.round}>
          <div className="round__head">
            <span className="round__title">
              {group.round === 0 ? '首轮取证' : `第 ${group.round} 轮 · 审校补查`}
            </span>
            <span className="label">ROUND {group.round}</span>
            <span className="label" style={{ marginLeft: 'auto' }}>
              {group.items.length} 个分支
            </span>
          </div>

          {group.items.map(({ key, item }) => (
            <div className="branch" key={key}>
              <span className="planitem__id">{item.id}</span>
              <span className="branch__q">{item.question}</span>
              {item.evidence_count === 0 ? (
                <Badge tone="amber">零证据</Badge>
              ) : (
                <span className="branch__ev" title={`${item.evidence_count} 条证据`}>
                  <span className="evbars" aria-hidden="true">
                    {Array.from({ length: 6 }, (_, i) => (
                      <i key={i} data-on={i < Math.min(6, item.evidence_count)} />
                    ))}
                  </span>
                  {item.evidence_count}
                </span>
              )}
            </div>
          ))}
        </div>
      ))}
    </div>
  )
}

export function ProgressPanel({ completed }: { completed: CompletedQuestion[] }) {
  const evidenceTotal = completed.reduce((sum, item) => sum + item.evidence_count, 0)

  return (
    <Panel
      index="B"
      title="取证进度"
      code="QUESTIONS"
      actions={
        <>
          <span className="label">
            分支 <b style={{ color: 'var(--ink)' }}>{completed.length}</b>
          </span>
          <span className="label">
            证据 <b style={{ color: 'var(--ink)' }}>{evidenceTotal}</b>
          </span>
        </>
      }
    >
      <RoundList completed={completed} />
    </Panel>
  )
}
