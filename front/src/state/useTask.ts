/**
 * React 绑定：把 TaskController 接到 useSyncExternalStore。
 * 任务切换、API 模式切换时整体重建控制器，旧订阅与旧回调随之作废。
 */

import { useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from 'react'
import type { ResearchApi } from '../api'
import type { DownloadKind } from '../api/http'
import type { ApprovalInterrupt, ResearchPlan, TaskStatus } from '../api/types'
import { TaskController, type TaskState } from './taskController'

const noopSubscribe = () => () => {}
const emptyState = (id: string): TaskState => ({
  id,
  snapshot: null,
  loading: true,
  refreshing: false,
  missing: false,
  loadError: null,
  connection: 'idle',
  liveStage: null,
  pendingInterrupt: null,
  streamError: null,
  retryAt: null,
  preview: '',
  previewIsFinal: false,
  gap: false,
  events: [],
  eventCount: 0,
  lastEventAt: 0,
  report: null,
  reportLoading: false,
  reportError: null,
  pending: null,
  downloading: null,
  actionError: null,
  snapshotAt: 0,
  runStartedAt: 0,
  stageStartedAt: 0,
  planTotal: 0,
})

export type UseTaskResult = {
  state: TaskState
  status: TaskStatus | null
  interrupt: ApprovalInterrupt | null
  stage: string | null
  refresh: () => Promise<void>
  approve: (editedPlan: ResearchPlan | null) => Promise<boolean>
  reject: () => Promise<boolean>
  continueRun: () => Promise<boolean>
  remove: () => Promise<boolean>
  loadReport: () => Promise<void>
  download: (kind: DownloadKind) => Promise<void>
  clearActionError: () => void
}

export function useTask(
  threadId: string | null,
  api: ResearchApi,
  onMissing?: (id: string) => void,
): UseTaskResult {
  const onMissingRef = useRef(onMissing)
  onMissingRef.current = onMissing

  const controller = useMemo(() => {
    if (!threadId) return null
    return new TaskController(threadId, api, (id) => onMissingRef.current?.(id))
  }, [threadId, api])

  useEffect(() => {
    if (!controller) return
    controller.open()
    return () => controller.dispose()
  }, [controller])

  const state = useSyncExternalStore(
    controller ? controller.subscribe : noopSubscribe,
    controller ? controller.getState : () => emptyState(threadId ?? ''),
  )

  const fallback = useCallback(async () => {}, [])

  return {
    state,
    status: controller ? controller.status : null,
    interrupt: controller ? controller.interrupt : null,
    stage: controller ? controller.stage : null,
    refresh: controller ? () => controller.refresh(true) : fallback,
    approve: controller ? (plan) => controller.approve(plan) : async () => false,
    reject: controller ? () => controller.reject() : async () => false,
    continueRun: controller ? () => controller.continueRun() : async () => false,
    remove: controller ? () => controller.remove() : async () => false,
    loadReport: controller ? () => controller.loadReport() : fallback,
    download: controller ? (kind) => controller.download(kind) : fallback,
    clearActionError: controller ? () => controller.clearActionError() : () => {},
  }
}
