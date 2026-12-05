/**
 * 与后端契约对应的数据类型。JSON 字段保持服务端的下划线命名。
 * 依据：前端文档 §2「状态与计划数据结构」、§5「报告、脚注与来源」。
 */

export type TaskStatus =
  | 'running'
  | 'waiting_model'
  | 'awaiting_approval'
  | 'completed'
  | 'failed'
  | 'interrupted'
  | 'stopped'

export type StageName = 'planner' | 'researcher' | 'critic' | 'writer'

export type SourceMode = 'online' | 'offline'

export const SOURCE_MODE_LABEL: Record<SourceMode, string> = {
  online: '联网调研',
  offline: '本地知识库',
}

export type KnowledgeDocument = {
  path: string
  title: string
  chunks: number
}

export type KnowledgeCatalog = {
  documents: KnowledgeDocument[]
  has_more: boolean
}

export type SubQuestion = {
  id: string
  question: string
  rationale: string
}

export type ResearchPlan = {
  topic: string
  sub_questions: SubQuestion[]
}

export type ApprovalInterrupt = {
  type: 'approve_plan'
  topic: string
  plan: ResearchPlan | null
  recalled_memories: string[]
  hint: string
}

export type CompletedQuestion = {
  id: string
  question: string
  round: number
  evidence_count: number
}

export type TaskSnapshot = {
  thread_id: string
  topic: string | null
  source_mode?: SourceMode
  status: TaskStatus
  stage: string | null
  completed_questions: CompletedQuestion[]
  interrupt: ApprovalInterrupt | null
  error: string | null
  retry_in_seconds: number | null
}

export type SourceLevel = 'arxiv' | 'github' | 'web' | 'kb'

export type ReportSource = {
  number: string
  level: SourceLevel
  label: string
  locator: string
  scope: string
  url: string | null
}

export type ReportResponse = {
  topic: string
  report: string
  sources: ReportSource[]
}

/** 任务是否仍有活动执行（决定是否保持 SSE 订阅）。 */
export function isActiveStatus(status: TaskStatus): boolean {
  return status === 'running' || status === 'waiting_model'
}

export const STATUS_LABEL: Record<TaskStatus, { cn: string; en: string; tone: string }> = {
  running: { cn: '执行中', en: 'RUNNING', tone: 'cyan' },
  waiting_model: { cn: '等待模型重试', en: 'WAITING MODEL', tone: 'amber' },
  awaiting_approval: { cn: '等待审批', en: 'AWAITING APPROVAL', tone: 'accent' },
  completed: { cn: '已完成', en: 'COMPLETED', tone: 'green' },
  failed: { cn: '执行失败', en: 'FAILED', tone: 'red' },
  interrupted: { cn: '已中断', en: 'INTERRUPTED', tone: 'amber' },
  stopped: { cn: '已停止', en: 'STOPPED', tone: '' },
}

export const STAGE_LABEL: Record<string, { cn: string; en: string }> = {
  planner: { cn: '生成计划', en: 'PLANNER' },
  researcher: { cn: '并行取证', en: 'RESEARCHER' },
  critic: { cn: '审校', en: 'CRITIC' },
  writer: { cn: '写作', en: 'WRITER' },
}
