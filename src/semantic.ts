/**
 * meow-memory — 语义召回层（semanticRecall）。
 *
 * 定位：词法 BM25（含混合召回的 PRF 近邻路）解决不了「意思一样、用词完全不同」
 * ——「库老了自己乱改」这类描述与记忆原文没有一个共同词。本层把查询与记忆都
 * 编码成稠密向量（默认 Xenova/bge-small-zh-v1.5，512 维、中文、24MB 量化版），
 * 余弦相似度排名后与词法名次做 RRF 融合。
 *
 * 三条铁律：
 *  1. 纯本地、零外部服务：向量由 @huggingface/transformers + onnxruntime-node 在
 *     fork 出的子进程里算，模型文件从 dsh-knowledge 的共享缓存目录读取（已下载
 *     401MB，不再重复下载）。
 *  2. 检索链不被拖死：向量缺失/模型未就绪/子进程异常时**退化为纯词法**，绝不抛
 *     错、绝不阻塞——首轮注入尤其不能因为模型没加载完就卡住。
 *  3. 增量：每条记忆的编码文本做 sha1，文本没变就不重编码，只补新条目；模型换了
 *     （或维度变了）整表作废重编码。
 *
 * 本文件只放纯函数与 SQLite 访问，子进程管理见 semantic-index.ts。
 */

import { createHash } from 'node:crypto'
import { DatabaseSync } from 'node:sqlite'
import type { RankedHit } from './bm25.js'

/** 向量检索默认模型：中文、512 维、CLS 池化、量化 ONNX 24MB。 */
export const DEFAULT_SEMANTIC_MODEL = 'Xenova/bge-small-zh-v1.5'

/** bge 系列查询侧必须加指令前缀（官方要求），文档侧不加——两侧不对称才准。 */
export const BGE_QUERY_INSTRUCTION = '为这个句子生成表示以用于检索相关文章：'

/** 模型名 → pooling。bge/bce 用 cls，e5/gte/qwen3 各自规则；未知回退 mean。 */
export function poolingForModel(model: string): 'cls' | 'mean' | 'last_token' {
  const id = String(model || '').toLowerCase()
  if (id.includes('qwen3')) return 'last_token'
  if (id.includes('bge') || id.includes('bce')) return 'cls'
  return 'mean'
}

/** 查询侧文本：bge 加指令前缀。 */
export function queryTextOf(query: string, model = DEFAULT_SEMANTIC_MODEL): string {
  const id = String(model || '').toLowerCase()
  const trimmed = query.trim()
  if (trimmed.length === 0) return ''
  if (id.includes('bge') && !id.includes('reranker')) return BGE_QUERY_INSTRUCTION + trimmed
  return trimmed
}

/** 参与编码的文档文本：标题 + 关键词 + 正文。关键词是人工/LMM 提炼的同义标签，
 *  对语义匹配有正贡献（「改名留痕」这类标签往往正好是查询用的说法）。 */
export function semanticTextOf(doc: {
  title?: string | null
  content: string
  keywords?: string[] | null
}): string {
  const parts: string[] = []
  const title = (doc.title ?? '').trim()
  if (title.length > 0) parts.push(title)
  const kw = (doc.keywords ?? []).filter((k) => typeof k === 'string' && k.trim().length > 0)
  if (kw.length > 0) parts.push(kw.join(' '))
  parts.push(doc.content)
  return parts.join('\n')
}

/** 编码文本指纹：只对「参与编码的文本」做散列，改正文/标题/关键词都会失效重编码。 */
export function hashSemanticText(text: string): string {
  return createHash('sha1').update(text, 'utf8').digest('hex').slice(0, 32)
}

/** 余弦相似度。维度不符、含非有限值、零向量一律返回 0（排序时等价于「不相似」）。 */
export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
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

/** Float32Array → Buffer（小端，与 SQLite BLOB 直通）。 */
export function encodeVector(vector: Float32Array): Buffer {
  return Buffer.from(vector.buffer, vector.byteOffset, vector.byteLength)
}

/** Buffer → Float32Array（复制一份，避免与已释放的底层内存共用视图）。 */
export function decodeVector(blob: Uint8Array): Float32Array {
  const copy = Buffer.from(blob.buffer, blob.byteOffset, blob.byteLength)
  return new Float32Array(copy.buffer, copy.byteOffset, Math.floor(copy.byteLength / 4)).slice()
}

export interface VectorRow {
  id: string
  model: string
  dim: number
  textHash: string
  vector: Float32Array
}

/**
 * 向量表（存进 memory.db 同库，随记忆库一起备份/迁移，不额外造第二个文件）。
 * 表名固定 mem_vectors；主键 (id, model)，同条目换模型可并存、旧模型行按需清理。
 */
export interface VectorStore {
  put(row: VectorRow): void
  get(id: string, model: string): { vector: Float32Array; textHash: string; dim: number } | undefined
  hashOf(id: string, model: string): string | undefined
  count(model: string): number
  loadAll(model: string): Map<string, Float32Array>
  prune(model: string, keepIds: Set<string>): number
  close(): void
}

export function createVectorStore(dbPath: string): VectorStore {
  const db = new DatabaseSync(dbPath)
  db.exec('PRAGMA journal_mode = WAL')
  db.exec('PRAGMA busy_timeout = 5000')
  db.exec(`CREATE TABLE IF NOT EXISTS mem_vectors (
    id TEXT NOT NULL,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    text_hash TEXT NOT NULL,
    vector BLOB NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (id, model)
  )`)
  return {
    put(row) {
      db.prepare(
        `INSERT INTO mem_vectors (id, model, dim, text_hash, vector, updated_at)
         VALUES (?, ?, ?, ?, ?, ?)
         ON CONFLICT(id, model) DO UPDATE SET
           dim = excluded.dim, text_hash = excluded.text_hash,
           vector = excluded.vector, updated_at = excluded.updated_at`,
      ).run(row.id, row.model, row.dim, row.textHash, encodeVector(row.vector), Date.now())
    },
    get(id, model) {
      const row = db.prepare('SELECT dim, text_hash, vector FROM mem_vectors WHERE id = ? AND model = ?').get(id, model) as
        | { dim: number; text_hash: string; vector: Uint8Array }
        | undefined
      if (row === undefined) return undefined
      return { dim: row.dim, textHash: row.text_hash, vector: decodeVector(row.vector) }
    },
    hashOf(id, model) {
      const row = db.prepare('SELECT text_hash FROM mem_vectors WHERE id = ? AND model = ?').get(id, model) as
        | { text_hash: string }
        | undefined
      return row?.text_hash
    },
    count(model) {
      const row = db.prepare('SELECT COUNT(*) AS n FROM mem_vectors WHERE model = ?').get(model) as { n: number }
      return row.n
    },
    loadAll(model) {
      const rows = db.prepare('SELECT id, vector FROM mem_vectors WHERE model = ?').all(model) as Array<{
        id: string
        vector: Uint8Array
      }>
      const out = new Map<string, Float32Array>()
      for (const row of rows) out.set(row.id, decodeVector(row.vector))
      return out
    },
    prune(model, keepIds) {
      const rows = db.prepare('SELECT id FROM mem_vectors WHERE model = ?').all(model) as Array<{ id: string }>
      const stmt = db.prepare('DELETE FROM mem_vectors WHERE id = ? AND model = ?')
      let removed = 0
      for (const { id } of rows) {
        if (keepIds.has(id)) continue
        stmt.run(id, model)
        removed += 1
      }
      return removed
    },
    close() {
      try {
        db.close()
      } catch {
        /* 关闭失败不阻塞调用方 */
      }
    },
  }
}

export interface SemanticRank {
  id: string
  score: number
}

/**
 * 名次融合（RRF）：把词法排名与语义排名合成一个顺序。
 *
 * 为什么用名次而不是分数：BM25 与余弦量纲完全不同（前者无上界、后者 [-1,1]），
 * 加权求和要调参且随库规模漂移；RRF 只看名次，零调参。
 *
 * 门槛为什么必须是**相对**的：bge-small-zh 在中文短文本上的余弦底噪很高——实测本库
 * 1841 条记忆，无关条目的中位数就有 0.33~0.43，最好的无关条目能到 0.47。固定绝对
 * 门槛（0.35）等于不设门槛，噪声条目会挤掉词法强命中。因此只放行「接近本次查询
 * 最高分」的条目（默认 top1 的 90%），绝对分再兜一道底。
 *
 * 语义路还要降权（默认 0.5）：语义名次只该在词法没命中时主导排序；词法已经给出
 * 强信号（BM25 分高）时，不能让一堆余弦 0.45 的弱相关条目把它顶下去。
 *
 * `pool` 是本次检索的候选全集（已按 level/project/status 过滤过）。语义路能把
 * 词法零命中的条目带进结果——这正是「意思一样、用词不同也能搜到」的实现方式；
 * 但只限 pool 内的条目，绝不引入被过滤掉的记忆。
 */
export function fuseRankings<T extends { id: string; level?: string; title?: string | null; content?: string; importance?: number; updated_at?: number }>(
  lexical: Array<RankedHit & { explain?: NonNullable<RankedHit['explain']> }>,
  semantic: SemanticRank[],
  opts: { rrfK?: number; k?: number; minSemantic?: number; semWeight?: number; relSemantic?: number; top1OverrideMin?: number; top1OverrideMargin?: number; protectLexicalTopMin?: number; pool?: Iterable<T> } = {},
): Array<RankedHit & { explain: NonNullable<RankedHit['explain']> & { semantic: number } }> {
  const rrfK = opts.rrfK ?? 60
  const k = opts.k ?? lexical.length
  const absMin = opts.minSemantic ?? 0.45
  const relMin = opts.relSemantic ?? 0.9
  const semWeight = opts.semWeight ?? 0.5
  // 实测（蜂巢 552 断言，2026-12-08）：融合改 top1 共 38 次，其中 35 次改错方向；词法 top1 本身 547/552 正确。
  // 结论：词法分够强时语义一律不许动 top1；只有词法弱（短查询/同义改写）才允许语义补位，
  // 且补位还需绝对分与领先幅度都够。
  const top1Min = opts.top1OverrideMin ?? 0.6
  const top1Margin = opts.top1OverrideMargin ?? 0.15
  const protectLexMin = opts.protectLexicalTopMin ?? 1
  const byId = new Map<string, RankedHit & { explain?: NonNullable<RankedHit['explain']> }>()
  for (const hit of lexical) byId.set(hit.id, hit)
  const poolById = new Map<string, T>()
  for (const doc of opts.pool ?? []) poolById.set(doc.id, doc)

  // 相对门槛：只保留「接近本次最高分」的条目。查询与全库都无关时 top1 本身也低，
  // 绝对门槛会把它整条路关掉——这正是想要的（此时纯词法结果更可信）。
  const ordered = [...semantic].sort((a, b) => b.score - a.score)
  const top1 = ordered.length > 0 ? ordered[0].score : 0
  const cutoff = Math.max(absMin, top1 * relMin)

  const semRankOf = new Map<string, number>()
  const semScore = new Map<string, number>()
  let rank = 0
  for (const hit of ordered) {
    if (hit.score < cutoff) continue
    if (!byId.has(hit.id)) {
      // 词法零命中：只有候选全集里有这条（本次过滤范围内）才可以补进来。
      const doc = poolById.get(hit.id)
      if (doc === undefined) continue
      byId.set(hit.id, {
        id: doc.id,
        level: doc.level ?? '',
        title: doc.title ?? null,
        content: doc.content ?? '',
        importance: doc.importance ?? 1,
        updated_at: doc.updated_at ?? 0,
        score: 0,
        explain: { bm25: 0, importance: doc.importance ?? 1, recencyWeight: 1, score: 0 },
      })
    }
    rank += 1
    semRankOf.set(hit.id, rank)
    semScore.set(hit.id, hit.score)
  }

  const lexRankOf = new Map<string, number>()
  lexical.forEach((hit, index) => lexRankOf.set(hit.id, index + 1))

  const fused = [...byId.values()].map((hit) => {
    const lexRank = lexRankOf.get(hit.id)
    const semRank = semRankOf.get(hit.id)
    let rrf = 0
    if (lexRank !== undefined) rrf += 1 / (rrfK + lexRank)
    if (semRank !== undefined) rrf += semWeight / (rrfK + semRank)
    const semantic = semScore.get(hit.id) ?? 0
    return {
      ...hit,
      explain: { ...(hit.explain ?? {}), semantic: Math.round(semantic * 1000) / 1000 },
      _rrf: rrf,
    } as RankedHit & { explain: NonNullable<RankedHit['explain']> & { semantic: number }; _rrf: number }
  })
  fused.sort((a, b) => b._rrf - a._rrf || a.updated_at - b.updated_at || (a.id < b.id ? -1 : 1))

  // top1 保护：词法第一名只有在「语义分明显更高」时才让位。
  const lexTopId = lexical.length > 0 ? lexical[0].id : undefined
  if (lexTopId !== undefined) {
    const lexTopSem = semScore.get(lexTopId) ?? 0
    const lexTopScore = lexical[0].score ?? 0
    const semTop = ordered.length > 0 ? ordered[0] : undefined
    const weakOverride = semTop !== undefined && semTop.id !== lexTopId
      && (lexTopScore >= protectLexMin || semTop.score < top1Min || semTop.score - lexTopSem < top1Margin)
    if (weakOverride) {
      const idx = fused.findIndex((hit) => hit.id === lexTopId)
      if (idx > 0) {
        const [top] = fused.splice(idx, 1)
        fused.unshift(top)
      }
    }
  }
  return fused.slice(0, k).map((hit) => {
    const { _rrf, ...rest } = hit as typeof hit & { _rrf: number }
    return rest
  })
}
