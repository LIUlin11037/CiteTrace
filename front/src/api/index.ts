/**
 * API 门面：真实后端与浏览器内模拟后端实现同一接口，
 * 上层（任务状态、订阅、审批、报告）完全不感知差异。
 */

import { http, type DownloadKind, type DownloadResult, type EventStreamLike } from './http'
import { MockResearchApi, type MockScenario } from './mock'
import type { ReportResponse, ResearchPlan, SourceMode, TaskSnapshot } from './types'

export type ApiMode = 'live' | 'mock'

export interface ResearchApi {
  readonly mode: ApiMode
  health(): Promise<{ status: string; default_source_mode?: SourceMode }>
  createResearch(topic: string, sourceMode?: SourceMode): Promise<{ thread_id: string }>
  getStatus(threadId: string): Promise<TaskSnapshot>
  resume(
    threadId: string,
    body: { approved: boolean; edited_plan?: ResearchPlan | null },
  ): Promise<{ thread_id: string; status: string }>
  continueTask(threadId: string): Promise<{ thread_id: string; status: string }>
  getReport(threadId: string): Promise<ReportResponse>
  download(threadId: string, kind: DownloadKind): Promise<DownloadResult>
  deleteTask(threadId: string): Promise<void>
  openStream(threadId: string): EventStreamLike
  /** 仅模拟模式提供。 */
  readonly debug?: {
    setScenario(scenario: MockScenario): void
    getScenario(): MockScenario
    dropConnection(threadId: string, mode?: 'short' | 'long'): void
    reset(): void
  }
}

export const liveApi: ResearchApi = {
  mode: 'live',
  health: () => http.health(),
  createResearch: (topic, sourceMode) => http.createResearch(topic, sourceMode),
  getStatus: (id) => http.getStatus(id),
  resume: (id, body) => http.resume(id, body),
  continueTask: (id) => http.continueTask(id),
  getReport: (id) => http.getReport(id),
  download: (id, kind) => http.download(id, kind),
  deleteTask: (id) => http.deleteTask(id),
  openStream: (id) => http.openStream(id),
}

const mock = new MockResearchApi()

export const mockApi: ResearchApi = {
  mode: 'mock',
  health: () => mock.health(),
  createResearch: (topic) => mock.createResearch(topic),
  getStatus: (id) => mock.getStatus(id),
  resume: (id, body) => mock.resume(id, body),
  continueTask: (id) => mock.continueTask(id),
  getReport: (id) => mock.getReport(id),
  download: (id, kind) => mock.download(id, kind),
  deleteTask: (id) => mock.deleteTask(id),
  openStream: (id) => mock.openStream(id),
  debug: mock.debug,
}

export function getApi(mode: ApiMode): ResearchApi {
  return mode === 'mock' ? mockApi : liveApi
}

export type { MockScenario }
export { MOCK_SCENARIOS } from './mock'
