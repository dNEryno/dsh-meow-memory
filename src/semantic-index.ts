/**
 * 语义索引运行期：子进程管理 + 增量编码 + 查询向量。
 *
 * 设计要点：
 * - 子进程（lib/semantic-worker.mjs）跑 @huggingface/transformers。宿主进程只做 IPC，
 *   原生内存（量化 bge-small 约 200–300MB）不进 DSH 主进程；子进程崩了只重建它。
 * - 懒启动：只有 semanticRecall 打开且真的要用向量时才 spawn，关着的时候一个字节
 *   内存都不占。
 * - 编码排队、串行批量（BATCH=32），每次最多处理 budgetMs 就不再往下做，下次检索
 *   接着做——建全库索引不能让某一次检索卡住几秒。
 * - 任何异常都吞掉并标记 not-ready，检索退化为纯词法（宁可少一路，不能搜不出）。
 */

import { fork } from 'node:child_process'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  DEFAULT_SEMANTIC_MODEL,
  hashSemanticText,
  poolingForModel,
  queryTextOf,
  semanticTextOf,
  type SemanticRank,
  type VectorStore,
} from './semantic.js'

const BATCH = 32
/** 单次调用里花在编码上的时间上限：超了就留到下次，绝不拖住当前检索。 */
const DEFAULT_BUDGET_MS = 4000
/** 子进程单次请求超时：模型首次加载 1~3s，给足余量。 */
const REQUEST_TIMEOUT_MS = 30_000

export interface SemanticIndexOptions {
  workerPath?: string
  modelDir: string
  model?: string
  cacheDir: string
}

export interface SemanticDoc {
  id: string
  title: string | null
  content: string
  keywords: string[]
}

/**
 * 子进程客户端：一次只允许一个在途请求（IPC 顺序天然串行），超时拒绝并重建。
 */
class EmbedChild {
  private child: ReturnType<typeof fork> | null = null
  private sequence = 0
  private pending = new Map<number, { resolve: (v: { vectors: Float32Array[]; dim: number }) => void; reject: (e: Error) => void; timer: NodeJS.Timeout }>()
  private readonly workerPath: string

  constructor(workerPath: string) {
    this.workerPath = workerPath
  }

  private spawn(): ReturnType<typeof fork> {
    if (this.child !== null) return this.child
    const child = fork(this.workerPath, [], {
      stdio: ['ignore', 'ignore', 'ignore', 'ipc'],
      serialization: 'advanced',
      execArgv: [],
      windowsHide: true,
      env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
    })
    // 不能 unref：fork 出的子进程带 IPC 通道，unref 会让父事件循环变空——正在
    // await 的编码请求永远等不到回包，进程直接被判定为「没有待办」而退出（实测
    // 表现为 Warning: Detected unsettled top-level await）。子进程由 dispose() 关闭。
    child.on('message', (value: unknown) => {
      if (this.child !== child) return
      const message = value as { id?: number; ok?: boolean; vectors?: Float32Array[]; dim?: number; error?: string }
      if (message === null || typeof message !== 'object' || typeof message.id !== 'number') return
      const entry = this.pending.get(message.id)
      if (entry === undefined) return
      this.pending.delete(message.id)
      clearTimeout(entry.timer)
      if (message.ok === true) entry.resolve({ vectors: message.vectors ?? [], dim: message.dim ?? 0 })
      else entry.reject(new Error(message.error ?? 'embed worker failed'))
    })
    const onGone = (): void => {
      if (this.child !== child) return
      this.child = null
      this.failPending(new Error('embed worker exited'))
    }
    child.on('exit', onGone)
    child.on('error', onGone)
    this.child = child
    return child
  }

  private failPending(error: Error): void {
    for (const entry of this.pending.values()) {
      clearTimeout(entry.timer)
      entry.reject(error)
    }
    this.pending.clear()
  }

  request(op: 'embed' | 'probe', texts: string[], modelDir: string, pooling: 'cls' | 'mean' | 'last_token'): Promise<{ vectors: Float32Array[]; dim: number }> {
    return new Promise((resolve, reject) => {
      let child: ReturnType<typeof fork>
      try {
        child = this.spawn()
      } catch (error) {
        reject(error instanceof Error ? error : new Error(String(error)))
        return
      }
      const id = ++this.sequence
      const timer = setTimeout(() => {
        this.pending.delete(id)
        // 超时说明子进程卡死（模型下载/内存不足），杀掉重建，别让后面的请求排队等死。
        try {
          child.kill()
        } catch {
          /* 杀不掉也要把 child 置空，下次重建 */
        }
        if (this.child === child) this.child = null
        reject(new Error(`embed worker timeout after ${REQUEST_TIMEOUT_MS}ms`))
      }, REQUEST_TIMEOUT_MS)
      timer.unref?.()
      this.pending.set(id, { resolve, reject, timer })
      try {
        child.send({ id, op, texts, modelDir, pooling })
      } catch (error) {
        this.pending.delete(id)
        clearTimeout(timer)
        reject(error instanceof Error ? error : new Error(String(error)))
      }
    })
  }

  close(): void {
    const child = this.child
    this.child = null
    this.failPending(new Error('embed worker closed'))
    if (child === null) return
    try {
      child.send({ id: ++this.sequence, op: 'shutdown' })
    } catch {
      /* 已死，直接 kill */
    }
    setTimeout(() => {
      try {
        child.kill()
      } catch {
        /* 已退出 */
      }
    }, 500).unref?.()
  }
}

export interface SemanticIndex {
  /** 查询向量：模型没就绪/编码失败返回 undefined（调用方退化为纯词法）。 */
  embedQuery(query: string): Promise<Float32Array | undefined>
  /** 文档向量：不加查询指令前缀（「这条记忆像哪条」是同向比较，不是检索查询）。 */
  embedRaw(text: string): Promise<Float32Array | undefined>
  /** 增量补编码：把 docs 里还没有向量（或文本已变）的条目编码入库。 */
  ensureIndexed(docs: SemanticDoc[], budgetMs?: number): Promise<{ encoded: number; pending: number }>
  /** 用查询向量对已入库条目打分，返回按分数降序的前 limit 条。 */
  search(queryVector: Float32Array, ids: Iterable<string>, limit: number): SemanticRank[]
  /** 已入库条目数（诊断用）。 */
  size(): number
  /** 取已入库向量（体检时按对比较余弦用；未入库返回 undefined）。 */
  vectorOf(id: string): Float32Array | undefined
  /** 关掉子进程（插件卸载时）。 */
  dispose(): void
  readonly model: string
}

export function createSemanticIndex(store: VectorStore, opts: SemanticIndexOptions): SemanticIndex {
  const model = opts.model ?? DEFAULT_SEMANTIC_MODEL
  const pooling = poolingForModel(model)
  const child = new EmbedChild(opts.workerPath ?? defaultWorkerPath())
  let vectors: Map<string, Float32Array> | null = null
  let loading: Promise<void> | null = null

  const loadVectors = (): Map<string, Float32Array> => {
    if (vectors !== null) return vectors
    vectors = store.loadAll(model)
    return vectors
  }

  const remember = (id: string, vector: Float32Array): void => {
    loadVectors().set(id, vector)
  }

  /**
   * 模型加载好之前不要反复 spawn 失败重试：失败一次后冷却 60s，避免每条消息
   * 都弹一次子进程（模型缺失时尤其致命）。
   */
  let failedUntil = 0
  const cooldown = 60_000

  const embed = async (texts: string[]): Promise<Float32Array[] | undefined> => {
    if (Date.now() < failedUntil) return undefined
    try {
      const result = await child.request('embed', texts, opts.modelDir, pooling)
      return result.vectors
    } catch (error) {
      failedUntil = Date.now() + cooldown
      console.error('[meow-memory] 语义编码失败，本轮退化为纯词法检索：', error instanceof Error ? error.message : String(error))
      return undefined
    }
  }

  return {
    model,
    async embedQuery(query: string): Promise<Float32Array | undefined> {
      const text = queryTextOf(query, model)
      if (text.length === 0) return undefined
      const out = await embed([text])
      return out?.[0]
    },
    async embedRaw(text: string): Promise<Float32Array | undefined> {
      const trimmed = text.trim()
      if (trimmed.length === 0) return undefined
      const out = await embed([trimmed])
      return out?.[0]
    },
    async ensureIndexed(docs: SemanticDoc[], budgetMs = DEFAULT_BUDGET_MS) {
      if (docs.length === 0) return { encoded: 0, pending: 0 }
      loadVectors()
      const todo: Array<{ doc: SemanticDoc; text: string; hash: string }> = []
      for (const doc of docs) {
        const text = semanticTextOf(doc)
        const hash = hashSemanticText(text)
        if (store.hashOf(doc.id, model) === hash) continue
        todo.push({ doc, text, hash })
      }
      if (todo.length === 0) return { encoded: 0, pending: 0 }
      const started = Date.now()
      let encoded = 0
      while (todo.length > 0 && Date.now() - started < budgetMs) {
        const batch = todo.splice(0, BATCH)
        const out = await embed(batch.map((item) => item.text))
        if (out === undefined) break
        for (let i = 0; i < batch.length; i++) {
          const vector = out[i]
          if (vector === undefined) continue
          const item = batch[i]
          store.put({ id: item.doc.id, model, dim: vector.length, textHash: item.hash, vector })
          remember(item.doc.id, vector)
          encoded += 1
        }
      }
      return { encoded, pending: todo.length }
    },
    search(queryVector: Float32Array, ids: Iterable<string>, limit: number): SemanticRank[] {
      const all = loadVectors()
      const out: SemanticRank[] = []
      for (const id of ids) {
        const vector = all.get(id)
        if (vector === undefined) continue
        out.push({ id, score: cosineOf(queryVector, vector) })
      }
      out.sort((a, b) => b.score - a.score)
      return out.slice(0, limit)
    },
    size() {
      return loadVectors().size
    },
    vectorOf(id: string): Float32Array | undefined {
      return loadVectors().get(id)
    },
    dispose() {
      child.close()
      vectors = null
    },
  }
}

/** 本地余弦实现（避免 semantic.ts ↔ semantic-index.ts 循环依赖时的初始化顺序问题）。 */
function cosineOf(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length || a.length === 0) return 0
  let dot = 0
  let na = 0
  let nb = 0
  for (let i = 0; i < a.length; i++) {
    const x = a[i]
    const y = b[i]
    if (!Number.isFinite(x) || !Number.isFinite(y)) return 0
    dot += x * y
    na += x * x
    nb += y * y
  }
  if (na === 0 || nb === 0) return 0
  return dot / (Math.sqrt(na) * Math.sqrt(nb))
}

/** lib/semantic-worker.mjs 与本文件同目录（build 后同在 lib/）。 */
function defaultWorkerPath(): string {
  const here = dirname(fileURLToPath(import.meta.url))
  return join(here, 'semantic-worker.mjs')
}
