import { useCallback, useEffect, useRef, useState } from 'react'
import { toDisplayMessage } from '../api/errors'
import { http } from '../api/http'
import type { KnowledgeDocument } from '../api/types'
import { Icon, Notice, Panel } from './Primitives'

export function KnowledgeBasePanel() {
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([])
  const [hasMore, setHasMore] = useState(false)
  const [reading, setReading] = useState(true)
  const [catalogError, setCatalogError] = useState<string>()
  const [file, setFile] = useState<File>()
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState<string>()
  const [uploaded, setUploaded] = useState<KnowledgeDocument>()
  const fileInput = useRef<HTMLInputElement>(null)
  const requestId = useRef(0)

  const load = useCallback(async (offset = 0) => {
    const id = ++requestId.current
    setReading(true)
    setCatalogError(undefined)
    try {
      const result = await http.getKnowledgeCatalog(offset)
      if (requestId.current !== id) return
      setDocuments((current) => offset ? [...current, ...result.documents] : result.documents)
      setHasMore(result.has_more)
    } catch (error) {
      if (requestId.current === id) setCatalogError(toDisplayMessage(error))
    } finally {
      if (requestId.current === id) setReading(false)
    }
  }, [])

  useEffect(() => {
    void load()
    return () => { requestId.current += 1 }
  }, [load])

  const upload = async () => {
    if (!file || uploading) return
    setUploading(true)
    setUploadError(undefined)
    setUploaded(undefined)
    try {
      const result = await http.uploadKnowledgeDocument(file)
      setUploaded(result)
      setFile(undefined)
      if (fileInput.current) fileInput.current.value = ''
      await load()
    } catch (error) {
      setUploadError(toDisplayMessage(error))
    } finally {
      setUploading(false)
    }
  }

  return (
    <Panel title="本地知识库" testId="knowledge-base-panel">
      <div className="col kb-panel">
        <p>本地知识库调研会从这里的已入库文档取证。嵌入和写作仍取决于服务端的模型配置。</p>
        <form className="field" onSubmit={(event) => {
          event.preventDefault()
          void upload()
        }}>
          <label htmlFor="knowledge-file">上传文档</label>
          <div className="row kb-upload">
            <input id="knowledge-file" ref={fileInput} type="file" className="input"
              accept=".pdf,.md,.markdown" disabled={uploading} onChange={(event) => {
                setFile(event.target.files?.[0])
                setUploadError(undefined)
                setUploaded(undefined)
              }} />
            <button type="submit" className="btn" disabled={!file || uploading} data-loading={uploading}>
              <Icon name="plus" />{uploading ? '正在入库' : '上传并入库'}
            </button>
          </div>
          <small>支持有文本层的 PDF 和 UTF-8 Markdown，每个文件最多 20 MB。</small>
          {uploadError && <span className="field__error" role="alert">{uploadError}</span>}
          {uploaded && <span role="status">已入库「{uploaded.title}」，共 {uploaded.chunks} 个片段。</span>}
        </form>
        <div className="row-between">
          <h3>已入库文档</h3>
          <button type="button" className="btn btn--ghost btn--sm" onClick={() => void load()}
            disabled={reading}>刷新列表</button>
        </div>
        {catalogError && <Notice tone="red" tag="知识库">{catalogError}</Notice>}
        {!catalogError && !documents.length && (
          <p role="status">{reading ? '正在读取已入库文档…' : '知识库为空，上传文档后即可开始本地调研。'}</p>
        )}
        {documents.length > 0 && (
          <ul className="kb-documents">
            {documents.map((doc) => (
              <li key={doc.path}>
                <span>
                  <strong>{doc.title}</strong>
                  <small>{doc.path}</small>
                </span>
                <span>{doc.chunks} 片段</span>
              </li>
            ))}
          </ul>
        )}
        {hasMore && <button type="button" className="btn btn--ghost btn--sm"
          disabled={reading} onClick={() => void load(documents.length)}>加载更多文档</button>}
      </div>
    </Panel>
  )
}
