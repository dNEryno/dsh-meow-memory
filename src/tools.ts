/**
 * meow-memory v2 — 工具面：memory_remember / memory_search / memory_read / memory_update。
 *
 * 写规则（进 description 给模型看）：
 * - fact/lesson 一句话直陈 ≤60 字（短是关键词命中注入的前提）；
 * - 用户介绍项目设计思路/框架/决策理由的原话必须保留措辞，不转述（project/lesson）；
 * - project 必填项目名（femo / meow-memory / meow-eyes / dsh …）；
 * - topic 必填标题（对象+动作，禁宽泛名）+ 建议目标句。
 */

import type { ToolDefinition, ToolRunContext } from '@deepseek-ai/dsh-tools'
import { appendFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { isAbsolute, join, resolve } from 'node:path'
import { findSimilar, search, tokenize, type RankedHit, type SimilarHit } from './bm25.js'
import { fuseRankings, semanticTextOf, cosineSimilarity, type SemanticRank } from './semantic.js'
import type { SemanticIndex } from './semantic-index.js'
import { getDb, getDreamWorkspace, globalProjectMarker, isGlobalProject, projectCovers, projectLabel, projectList, relativeTime, type Level, LEVELS, type MemoryPatch, type MemoryRow, type ProjectSubcategory, PROJECT_SUBCATEGORIES } from './db.js'
import { fillTemplate, keyedValue } from './prompt-loader.js'
import { activeHomeDir, homeDirPresets, resolveHomeDir, switchHomeDir } from './home-dir.js'
import { REFLECT_MARKER } from './reflect.js'
import { DREAM_MARKER } from './dream.js'

/** tools.md 键值取用（prompt 文案外置 v0.19.0）：缺键时 keyedValue throw。 */
const T = (key: string): string => keyedValue('tools', key)
/**
 * 隐私倾向红线句（privacy.enabled=true 时拼进 memory_remember / memory_update 描述）：
 * 要求模型不把密钥/Token 等敏感信息原文写进记忆。这是 prompt 级约束（模型可能不听、
 * 认不出的凭据形态照样漏），不是写入闸门——产品取舍（默认全记 + 用户可开）由设置页
 * hint 向用户说明。文案外置但单独 try/catch：实例 prompts 覆盖层可能是老版本、没有
 * privacy.line 键（keyedValue 缺键 throw）——回退空串，绝不因文案缺失炸掉工具注册。
 */
function privacySuffix(privacy: boolean): string {
  if (!privacy) return ''
  try {
    return `\n${keyedValue('tools', 'privacy.line')}`
  } catch {
    return ''
  }
}
/** 框架词/报错文案（labels.md）：与工具描述同源，随语言包走。 */
const L = (key: string, params?: Record<string, string>): string => fillTemplate(keyedValue('labels', key), params)
import { buildProjectSectionText, markProjectQueried, markWritten, readSeen, markAccessed, markSearched, setCurrentProject, readArchiveReceipt, setArchiveReceipt } from './inject.js'

export type { Level }

// ── 记忆门控（issue #38/#28）：host 注册工具时注入判定器 ─────────────────────
// 读档 = skip_inject / disabledWorkspaces → search/read/findSimilar/project 拒绝；
// 写档 = skip_write / disabledWorkspaces → remember/update 拒绝（整理轮豁免由 host
// 侧的 refuseWrite 闭包判定——工具层不感知轮次语义）。refusal 文案随既有工具错误
// 通道（throw new Error）走，模型可直接读到原因。
export interface MemoryToolGate {
  refuseRead?: (workspace: string, sessionId: string | null) => string | null
  refuseWrite?: (workspace: string, sessionId: string | null) => string | null
}

let toolGate: MemoryToolGate | undefined
/** host 在 apply 时注入门控判定器（活配置闭包；随插件重载重建）。 */
export function setMemoryToolGate(gate: MemoryToolGate | undefined): void {
  toolGate = gate
}

/** 门控检查：拒绝时抛出带理由的 Error（工具错误的既有通道）。 */
function refuseOrThrow(kind: 'read' | 'write', exec: ToolRunContext): void {
  if (toolGate === undefined) return
  const workspace = workspaceOf(exec)
  if (workspace === undefined) return
  const sessionId = sessionIdOf(exec)
  const refusal = kind === 'read' ? toolGate.refuseRead?.(workspace, sessionId) : toolGate.refuseWrite?.(workspace, sessionId)
  if (refusal !== null && refusal !== undefined) throw new Error(refusal)
}

// ── 参数通道兜底（issue #24）────────────────────────────────────────────────
// 部分宿主/模型走 XML 参数通道时，schema 声明为 array/number/boolean 的值会以
// **字符串**形态到达 execute（用户实测：keywords 变成 '["代码审计","静态扫描"]'
// 这类 JSON 文本，50 余次调用只有 1 次成功）。旧实现只认 Array.isArray，其余一律
// 判「必填」清空 → memory_remember 在该类宿主上完全不可用，逼得用户绕过插件直接写
// sqlite。这里统一做「能救就救」的归一：形态不对但语义可解析就照收，绝不因为通道
// 差异丢参数；只有真的解析不出才报错。

/** 参数形态描述（报错文案用，帮用户/模型定位通道问题）。 */
function describeArg(value: unknown): string {
  if (typeof value === 'string') return `string("${value.slice(0, 40)}")`
  if (Array.isArray(value)) return `array(${value.length})`
  if (value === null) return 'null'
  return typeof value
}

/**
 * 关键词归一：数组 / JSON 数组文本 / 「a, b」分隔文本 → string[]（去空白、丢空串、保持顺序）。
 * 递归处理「数组里套 JSON 文本」的形态（如 ['["a","b"]']）。
 */
export function normalizeKeywords(raw: unknown): string[] {
  const out: string[] = []
  const push = (v: string): void => {
    const t = v.trim()
    if (t.length > 0) out.push(t)
  }
  const walk = (v: unknown): void => {
    if (Array.isArray(v)) {
      for (const item of v) walk(item)
      return
    }
    if (typeof v !== 'string') return
    const text = v.trim()
    if (text.length === 0) return
    if (text.startsWith('[')) {
      try {
        const parsed: unknown = JSON.parse(text)
        if (Array.isArray(parsed)) {
          walk(parsed)
          return
        }
      } catch { /* 非法 JSON（如 '[a, b]'）：剥掉方括号按分隔文本处理 */ }
      walk(text.replace(/^\[+|\]+$/g, ''))
      return
    }
    if (/[,，、;；\n]/.test(text)) {
      for (const part of text.split(/[,，、;；\n]+/)) push(part)
      return
    }
    push(text)
  }
  walk(raw)
  return out
}

/** 数值归一：number 原样（非有限值视为未提供）；纯数字字符串（'2' / '2.0'）→ number；其余 undefined。 */
export function coerceNumber(raw: unknown): number | undefined {
  if (typeof raw === 'number') return Number.isFinite(raw) ? raw : undefined
  if (typeof raw === 'string') {
    const t = raw.trim()
    if (t.length === 0) return undefined
    const n = Number(t)
    return Number.isFinite(n) ? n : undefined
  }
  return undefined
}

/** 布尔归一：true / 'true' / '1' / 'yes' / 'y' / 1 → true；其余 false。 */
export function coerceBoolean(raw: unknown): boolean {
  if (raw === true) return true
  if (typeof raw === 'number') return raw === 1
  if (typeof raw === 'string') return ['true', '1', 'yes', 'y'].includes(raw.trim().toLowerCase())
  return false
}

/** 检索范围过滤（查询参数）：只按 project/status/days 过滤。
 *  已见（injected+searched）与本 session 建立的记忆不再预排除——search 先全量排名，
 *  前 5 条无脑取（不排除任何记忆），第 6 名起绕开已见补齐（用户拍板 2026-08-19）。 */
function filterSearchable(
  rows: MemoryRow[],
  opts: { project?: string[] | null; status?: string[] | null; days?: number | null },
): MemoryRow[] {
  return rows.filter((r) => {
    // project 多选（OR 语义）：任一项目覆盖即通过；"全局"/未标记天然覆盖。
    if (opts.project && opts.project.length > 0 && !opts.project.some((p) => projectCovers(r.project, p))) return false
    // status 多选（OR 语义）：'all' 表示不过滤。
    const statuses = opts.status?.filter((s) => s !== 'all') ?? []
    if (statuses.length > 0 && !statuses.includes(r.status)) return false
    if (opts.days && Date.now() - r.created_at > opts.days * 86_400_000) return false
    return true
  })
}

export function workspaceOf(exec: ToolRunContext): string | undefined {
  const cwd = exec.agent?.session?.header?.cwd
  if (typeof cwd === 'string' && cwd.length > 0) return cwd
  return getDreamWorkspace() ?? undefined
}

export function sessionIdOf(exec: ToolRunContext): string | null {
  const header = (exec.agent?.session?.header ?? {}) as { id?: unknown; parentSession?: unknown; origin?: unknown }
  const id = typeof header.id === 'string' && header.id.length > 0 ? header.id : null
  // 子 agent（origin='subagent'）：source_session 继承母窗口（用户拍板：子 agent 写记忆归属父窗口）。
  // 注意：GUI fork/续写的主会话也有 parentSession 但 origin 无——不继承（它是独立主会话）。
  if (header.origin === 'subagent' && header.parentSession !== undefined) {
    const p = header.parentSession
    if (typeof p === 'string' && p.length > 0) return p
    if (p !== null && typeof p === 'object' && typeof (p as { id?: unknown }).id === 'string') {
      return (p as { id: string }).id
    }
  }
  return id
}

/** 自动提取关键词：bigram 词频 top N（去重、去纯数字）。 */
export function extractKeywords(content: string, n = 10): string[] {
  const freq = new Map<string, number>()
  for (const t of tokenize(content)) {
    if (/^[0-9]+$/.test(t)) continue
    freq.set(t, (freq.get(t) ?? 0) + 1)
  }
  return [...freq.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, n)
    .map(([t]) => t)
}

/** bigram Jaccard 相似度（去重用）。 */
export function similarity(a: string, b: string): number {
  const sa = new Set(tokenize(a))
  const sb = new Set(tokenize(b))
  if (sa.size === 0 || sb.size === 0) return 0
  let inter = 0
  for (const t of sa) if (sb.has(t)) inter++
  return inter / (sa.size + sb.size - inter)
}

const DEDUP_THRESHOLD = 0.8
/** 语义去重门槛（#semantic）：写入时若同层存在「意思几乎一样」的条目，也该合并。
 *  依据：bge-small-zh 在本库 active 内部的最近邻中位是 0.81、≥0.95 只占 0.2%、
 *  ≥0.90 只占 4.8%——0.95 是「几乎同一句话」的安全线。字面那条只是防呆下限
 *  （0.35，够低，允许完全换措辞；又不至于把「同主题的另一件事」合掉）。 */
/**
 * 别名扩词（2026-12-08 评测 o051i-1）：query 里出现别名 → 补实体；出现实体 → 补别名。
 * 只扩词面、不改召回单元；上限 maxExtra 防止 query 被扩成噪声。
 */
export function parseAliasList(input: string): string[] {
  const t = input.trim()
  if (t === '') return []
  if (t.startsWith('[')) {
    try {
      const v: unknown = JSON.parse(t)
      if (Array.isArray(v)) return v.map((x) => String(x))
    } catch {
      // 不是合法 JSON 就落回分隔符解析
    }
  }
  return t.split(/[,，、;；]/).map((x) => x.trim()).filter((x) => x.length > 0)
}

export function expandQueryByAliases(query: string, pairs: Array<{ entity: string; alias: string }>, maxExtra = 12): string {
  const q = query.toLowerCase()
  if (q.length === 0 || pairs.length === 0) return query
  const extras: string[] = []
  for (const { entity, alias } of pairs) {
    const e = entity.toLowerCase()
    const a = alias.toLowerCase()
    if (e.length === 0 || a.length === 0) continue
    if (q.includes(a) && !q.includes(e)) extras.push(entity)
    else if (q.includes(e) && !q.includes(a)) extras.push(alias)
    if (extras.length >= maxExtra) break
  }
  return extras.length === 0 ? query : `${query} ${extras.join(' ')}`
}

const SEMANTIC_DEDUP_SCORE = 0.95
const SEMANTIC_DEDUP_LITERAL = 0.35
/** 写入侧判重的精排门槛（#rerank）：余弦这条线在 0.90~0.95 段彻底分不开——真重复
 *  与「同主题的另一件事」混在一起，实测取 15 对真重复与 15 对无关对做双向精排，
 *  真重复取较小侧中位 0.998（最差 0.428）、无关对中位 0.015（最高 0.295），
 *  0.6 落在两条分布的中间偏安全一侧。必须**双向取较小值**：有一对 cos 仅 0.498，
 *  正向 0.018、反向 1.000，只看一个方向会把「单侧蕴含」判成重复。 */
const RERANK_DEDUP_SCORE = 0.6
/** 送进精排候选打分的余弦候选条数（取语义最近的前 3 条，够覆盖同义改写）。 */
const RERANK_DEDUP_CANDIDATES = 3
/** 预筛：进精排前先用余弦挡掉明显无关的，避免把 3 条都给到 0.3 的噪音上白跑模型。 */
const RERANK_DEDUP_PREFILTER = 0.6
/** 跨层合并判定（#merge）：用户 2026-12-06 拍板「同级的，或者不同级但是也同义的
 *  也可以合并」。跨层没有「同层」这层保险，只能靠双高门槛：语义 ≥0.92 且字面 ≥0.40。
 *  （全库实测：跨层满足该条件的对约 15 组，人工复核全部是真重复或同一件事的分身。） */
const CROSS_LEVEL_MERGE_SCORE = 0.92
const CROSS_LEVEL_MERGE_LITERAL = 0.4
/** RRF 常数与语义路权重（与 memory_search / 命中链路同口径，便于解释输出对得上）。 */
const RRF_K = 60
const SEM_WEIGHT = 0.5

/** 归档护栏阈值：importance 达到这个数的条目要归档，必须指名 successor_id。
 *  依据用户 2026-12-06 的原话「我好不容易攒的记忆你找不回来那不浪费了吗」——
 *  实测 680 条归档里 85% 没有后继条目，且归档后检索层直接滤掉、永不复活。 */
const ARCHIVE_GUARD_IMPORTANCE = 3
/** 语义孤条护栏（#semantic）：低分条目归档前看语义最近邻，低于此值 = 库里的独一份，
 *  归档就再也想不起来。0.729 取自全库实测「最近邻 ×0.90 分位线」——低于它的只有
 *  110 条（占 6%），人工核对全部是彼此无关的独立事实，与「孤条」定义吻合。 */
const LONELY_NEIGHBOR_SCORE = 0.729
/** 写后即编码的预算（毫秒）：只编一条，正常几十毫秒；给 5 秒是给首次冷启动（加载
 *  模型约 2 秒）留余量。超了也不阻塞写入——ensureIndexed 到点就返回 pending。 */
const PERSIST_BUDGET_MS = 5000

// ── editHistory_infoFrom（建议三：编辑史/出处审计列）────────────────────────────
// #117 诊断标志：事件流不可读时每进程只响一次（console.warn + edit-diag.log）。
let editDiagLogged = false
// 每次落库写入追加一条事件，分号分隔；列由 db.upgrade 补列、老数据 null。格式：
//   场景-动作-会话短id-turn(n)        —— 随手记：写入在第 n 轮，出处=第 n 轮本身
//   场景-动作-会话短id-turnRange(a,b) —— 反思/整理：写入在第 b 轮，素材=第 a..b-1 轮
//   （b=处理轮本身，含头不含尾；a=上次同类标记所在轮+1，无标记=1）
// 场景由当前轮内的插件标记消息判定（[meow-memory-reflect] / [meow-memory-dream]；
// steer 指令帧无 source 字段，按标记文本匹配）。都不匹配=jot。事件流经
// sessionEventsForEdit 兼容读取（ownEvents() 优先，宿主差异见函数注释）。会话短 id=剥 "session-" 前缀取前 8 位（dream 日志
// shortSessionId 同款惯例；uuid 首段纯十六进制，不会吃进分隔符）。每个事件自带头部
// 会话 id——跨会话编辑同一条记忆时出处不指错日志。拿不到坐标（无会话）不追加、
// 绝不影响写入；cap 10，出生事件永远保留。

/** 会话日志事件的最小形状（只认 type/user 文本，其他事件原样跳过）。 */
type EditEvent = { type?: string; data?: { content?: Array<{ type?: string; text?: string }> } }

/** user/message 事件的可见文本（steer 指令帧无 source，按标记文本判定）。 */
function editUserTextOf(e: EditEvent): string {
  const content = e.data?.content
  if (!Array.isArray(content)) return ''
  return content.map((b) => (b?.type === 'text' && typeof b.text === 'string' ? b.text : '')).join(' ')
}

/** 会话事件兼容读取（rc.2/rc.3 内核包实测）：0.2.x 移除了 events getter，rc.3 拍板的
 *  同步读 API 是 snapshotEvents()（全量含 seed，turn 计数跨 fork/恢复更正确），ownEvents()
 *  已标废弃但仍在。访问链 snapshotEvents() → ownEvents() → events，每步 try/catch——
 *  宿主 shim 可能抛、可能包一层代理。全部失败返回 []，由调用方决定降级（宁可没数据
 *  不可错数，见 editContextOf）。 */
function sessionEventsForEdit(session: { events?: unknown; ownEvents?: unknown; snapshotEvents?: unknown } | undefined | null): EditEvent[] {
  const tryCall = (fn: unknown): unknown => {
    try { return typeof fn === 'function' ? (fn as () => unknown).call(session) : undefined } catch { return undefined }
  }
  const snap = tryCall((session as { snapshotEvents?: unknown } | undefined)?.snapshotEvents)
  if (Array.isArray(snap) && snap.length > 0) return snap as EditEvent[]
  const own = tryCall((session as { ownEvents?: unknown } | undefined)?.ownEvents)
  if (Array.isArray(own) && own.length > 0) return own as EditEvent[]
  const evs = (session as { events?: unknown } | undefined)?.events
  if (Array.isArray(evs) && evs.length > 0) return evs as EditEvent[]
  return []
}

/** 会话短 id：剥 "session-" 前缀取前 8 位（与 dream 日志 shortSessionId 同款语义）。 */
function editShortIdOf(sid: string): string {
  return (sid.startsWith('session-') ? sid.slice(8) : sid).slice(0, 8)
}

/** 写入事件坐标：轮次自 session.events 数 turn/start；场景由当前轮内的标记消息判定；
 *  reflect/dream 场景再扫当前轮之前的日志取上次同类标记所在轮（+1=素材起点）。
 *  会话取 exec.agent.session.header.id（实际执行写入的会话，子代理=子代理自己的会话），
 *  不用 sessionIdOf（它按既定惯例把子代理归属父窗口，那是 source_session 的语义）。 */
function editContextOf(exec: ToolRunContext, workspace: string, dir: string): { shortId: string; turn: number; fromTurn: number | null; scenario: 'jot' | 'reflect' | 'dream' } | null {
  const header = (exec.agent as { session?: { header?: { id?: unknown } } } | undefined)?.session?.header
  const sid = typeof header?.id === 'string' && header.id.length > 0 ? header.id : null
  if (sid === null) return null
  const events = sessionEventsForEdit((exec.agent as { session?: { events?: unknown; ownEvents?: unknown; snapshotEvents?: unknown } }).session)
  if (events.length === 0) {
    // 事件流不可读 → editHistory 停止记录（宁可没数据不可错数；写入不受影响）。
    // #117 教训：静默失效只有查库才能发现——每进程一次性响诊断，带探针结果，
    // 宿主漂移（shim 改形状/换会话实现）从此可从日志直接定位。
    if (!editDiagLogged) {
      editDiagLogged = true
      const session = (exec.agent as { session?: Record<string, unknown> } | undefined)?.session
      const probe = {
        agent: exec.agent !== undefined,
        session: session !== undefined,
        headerId: typeof (session?.header as { id?: unknown } | undefined)?.id === 'string' ? 'string' : typeof session?.header?.id,
        cwd: typeof session?.header?.cwd,
        snapshotEvents: typeof session?.snapshotEvents,
        ownEvents: typeof session?.ownEvents,
        events: typeof session?.events,
      }
      const line = `[meow-memory] editHistory 停止记录：会话事件流不可读（每进程一次性诊断）probe=${JSON.stringify(probe)}`
      console.warn(line)
      try {
        if (workspace) appendFileSync(join(workspace, dir, 'edit-diag.log'), `[${new Date().toISOString()}] ${line}\n`)
      } catch { /* 日志失败不阻塞 */ }
    }
    return null
  }
  let turn = 0
  let turnStartIdx = -1
  for (let i = 0; i < events.length; i++) {
    if (events[i]?.type === 'turn/start') { turn++; turnStartIdx = i }
  }
  // 场景：当前轮（最后一个 turn/start 之后）内的插件标记消息（dream 多组 steer 同轮）
  let scenario: 'jot' | 'reflect' | 'dream' = 'jot'
  for (let i = turnStartIdx + 1; i < events.length; i++) {
    const text = editUserTextOf(events[i])
    if (text.includes(DREAM_MARKER)) { scenario = 'dream'; break }
    if (text.includes(REFLECT_MARKER)) { scenario = 'reflect'; break }
  }
  // reflect/dream 场景：素材起点 = 上次同类标记所在轮 + 1（无标记=1；含头不含尾）
  let fromTurn: number | null = null
  if (scenario !== 'jot') {
    const marker = scenario === 'dream' ? DREAM_MARKER : REFLECT_MARKER
    let markerTurn = 0
    let t = 0
    for (let i = 0; i < turnStartIdx; i++) {
      if (events[i]?.type === 'turn/start') { t++ }
      else if (editUserTextOf(events[i]).includes(marker)) markerTurn = t
    }
    fromTurn = markerTurn + 1
  }
  return { shortId: editShortIdOf(sid), turn: turn > 0 ? turn : 1, fromTurn, scenario }
}

/** 事件串：场景-动作-会话短id-位置。 */
function editEventOf(ctx: NonNullable<ReturnType<typeof editContextOf>>, action: 'remember' | 'update' | 'archive' | 'stale' | 'restore' | 'merge'): string {
  const loc = ctx.fromTurn !== null ? `turnRange(${ctx.fromTurn},${ctx.turn})` : `turn(${ctx.turn})`
  return `${ctx.scenario}-${action}-${ctx.shortId}-${loc}`
}

/** 追加事件并 cap：超过 10 条时保留第 0 条（出生事件）+ 最近 9 条。 */
function appendEditEvent(existing: string | null | undefined, event: string): string {
  const events = typeof existing === 'string' && existing.trim().length > 0 ? existing.split('; ') : []
  events.push(event)
  if (events.length > 10) return [events[0], ...events.slice(-9)].join('; ')
  return events.join('; ')
}

/**
 * 写后即编码（#semantic）：记忆落库的那一刻就把正文算成向量写进 mem_vectors。
 *
 * 为什么必须在这里做：其余各处的语义路都是「用到时才 ensureIndexed」，即新写的记忆要等
 * 下一次 memory_search / find_similar / audit / merge 才补上向量；命中注入虽每轮跑，但只
 * 编码候选池里的 fact/lesson/rules/topic，且排除本会话自己建的。结果是「刚记住的事，这轮
 * 问同义说法还搜不到」——用户要的是写完即含语义，不是等下次。
 *
 * 失败只打日志：向量是加速层，编码炸了也不能把记忆本身写丢。
 */
async function persistVector(index: SemanticIndex | undefined, row: { id: string; title: string | null; content: string; keywords: string[] }): Promise<void> {
  if (index === undefined) return
  try {
    await index.ensureIndexed([{ id: row.id, title: row.title, content: row.content, keywords: row.keywords }], PERSIST_BUDGET_MS)
  } catch (error) {
    console.error('[meow-memory] 写后编码失败（记忆已落库，向量等下次检索补）：', error instanceof Error ? error.message : String(error))
  }
}

function rememberTool(dir: string, privacy: boolean, reco: RecallOptions = {}): ToolDefinition {
  // 写入侧语义去重（#semantic）：bigram 只看字面，换个说法写同一件事合不掉。
  const semanticOn = (): boolean => reco.semanticRecall?.() === true
  const rerankDedupOf = (): number => {
    const value = reco.dedupRerankScore?.()
    return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1 ? value : RERANK_DEDUP_SCORE
  }
  return {
    name: 'memory_remember',
    description: T('memory_remember.description') + privacySuffix(privacy),
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['content', 'project', 'importance'],
      properties: {
        content: { type: 'string', description: T('memory_remember.param.content') },
        level: {
          type: 'string',
          enum: [...LEVELS],
          default: 'fact',
          description: T('memory_remember.param.level'),
        },
        project: { type: 'string', description: T('memory_remember.param.project') },
        subcategory: { type: 'string', enum: [...PROJECT_SUBCATEGORIES], description: T('memory_remember.param.subcategory') },
        goal: { type: 'string', description: T('memory_remember.param.goal') },
        importance: { type: 'integer', default: 1, description: T('memory_remember.param.importance') },
        corrected: { type: 'boolean', default: false, description: T('memory_remember.param.corrected') },
        // #124：keywords 不再 required（缺失时 execute 自动 bigram 提取），且类型放宽
        // anyOf [array, string]——deepseek-v4.1-flash 实测 9 次调用 0 次写出合法数组
        //（5 次裸逗号列表/4 次逗号串），逗号串形态 normalizeKeywords 本就支持，schema
        // 却只允许数组（实现宽容、schema 严格），参数在宿主 JSON.parse/校验阶段就判死。
        // 注：裸逗号列表（非法 JSON）死在宿主解析层，schema 修不到——本放宽对它是
        // 间接引导（string 合法 → 模型更可能写出带引号的合法形态）。
        keywords: {
          anyOf: [
            { type: 'array', items: { type: 'string' } },
            { type: 'string' },
          ],
          description: T('memory_remember.param.keywords'),
        },
        entity: { type: 'string', description: '实体名（配 aliases 用）：如「指南」；省略则取第一个关键词。' },
        aliases: {
          anyOf: [
            { type: 'array', items: { type: 'string' } },
            { type: 'string' },
          ],
          description: '该实体的等价叫法（如「光幕、界面、词条」）。登记后检索时双向扩词。',
        },
        scene: { type: 'string', description: '场景名（同一章含多个场景时，按场景各写一条 topic，而不是把整章塞进一条）。存为字段，不拼进正文。' },
        slots: {
          type: 'object',
          description: '槽位：voice/who/where/when/mood/prop/action。voice=这句话是谁说的（叙述者推断写「叙述者」）；情绪写清是谁的情绪（如「温迪：悲伤→坚定」）；省略则该槽位视为未记录。',
          properties: {
            voice: { type: 'string' },
            who: { type: 'string' },
            where: { type: 'string' },
            when: { type: 'string' },
            mood: { type: 'string' },
            prop: { type: 'string' },
            action: { type: 'string' },
          },
        },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['ok'],
        properties: {
          ok: { type: 'boolean' },
          id: { type: 'string' },
          level: { type: 'string' },
          merged: { type: 'boolean' },
          keywords: { type: 'array', items: { type: 'string' }, description: T('memory_remember.out.keywords') },
          project: { type: 'string', description: T('memory_remember.out.project') },
          dfHint: { type: 'string', description: '高频词提醒（#126 写入侧）：关键词在活跃库中占比过高时的改词建议' },
          aliases: { type: 'number', description: '本次新登记的别名条数（0/省略=没新增）' },
          warn: { type: 'array', items: { type: 'string' }, description: '写侧提示（不阻断，建议按提示补 scene/voice）' },
        },
      },
      render: (_args, value) => {
        const v = value as { level?: unknown; merged?: unknown; id?: unknown; keywords?: unknown; project?: unknown; dfHint?: unknown; warn?: unknown }
        const kw = Array.isArray(v.keywords) && v.keywords.length > 0 ? `关键词：${v.keywords.join(' / ')}。` : ''
        const proj = typeof v.project === 'string' ? `项目：${v.project}。` : ''
        const hint = typeof v.dfHint === 'string' ? ` ${v.dfHint}` : ''
        const head = v.merged ? '✅ 已合并到已有条目' : '✅ 记忆已写入'
        // 写侧提示必须进渲染文本：只放结构化字段，模型在对话里看不到（等同没提示）。
        const warns = Array.isArray(v.warn) ? v.warn.filter((x): x is string => typeof x === 'string') : []
        const warnText = warns.length > 0 ? `\n\n⚠ 建议补写：\n${warns.map((w) => `- ${w}`).join('\n')}` : ''
        return [{
          type: 'text' as const,
          text: `${head}（${String(v.level ?? 'fact')}${typeof v.id === 'string' ? `，id=${v.id}` : ''}）。${proj}${kw}无需重复调用本工具。${hint}${warnText}`,
        }]
      },
    },
    async execute(args: unknown, exec: ToolRunContext) {
      refuseOrThrow('write', exec)
      const parsed = args as { content?: unknown; level?: unknown; project?: unknown; subcategory?: unknown; goal?: unknown; importance?: unknown; corrected?: unknown; keywords?: unknown; entity?: unknown; aliases?: unknown }
      const content = typeof parsed.content === 'string' ? parsed.content.trim() : ''
      // 四必填：缺失逐个报错并引导重填（用户拍板 2026-08-19）。
      if (content.length === 0) throw new Error(L('remember.error.content'))
      const project = typeof parsed.project === 'string' && parsed.project.trim() ? parsed.project.trim() : null
      if (project === null) throw new Error(L('remember.error.project', { global: globalProjectMarker() }))
      let keywords = normalizeKeywords(parsed.keywords)
      if (keywords.length === 0) {
        // 区分「压根没传」与「传了但解析不出任何关键词」（issue #24）：旧实现两者都
        // 报「必填」，用户明明带了 8-13 个关键词却被告知没填，排查方向被带偏。
        // #124：「压根没传」改为自动 bigram 提取兜底（tools.md 描述「不传则自动
        // bigram 提取」此前与实现不符——实现是抛错；现在让文档成真，消掉这个模型
        // 最容易写错的必填字段）；兜底也提不出（content 过短/无内容词）才报必填。
        // 「传了但归一为空」（如 "、"）→ 保留 keywordsEmpty 报错引导（issue #24 语义不动）。
        const missing = parsed.keywords === undefined || parsed.keywords === null
          || (typeof parsed.keywords === 'string' && parsed.keywords.trim() === '')
          || (Array.isArray(parsed.keywords) && parsed.keywords.length === 0)
        if (missing) {
          const auto = extractKeywords(content)
          if (auto.length === 0) throw new Error(L('remember.error.keywords'))
          keywords = auto
        } else {
          throw new Error(L('remember.error.keywordsEmpty', { received: describeArg(parsed.keywords) }))
        }
      }
      const importanceRaw = coerceNumber(parsed.importance)
      if (importanceRaw === undefined) throw new Error(L('remember.error.importance'))
      const level: Level = typeof parsed.level === 'string' && (LEVELS as readonly string[]).includes(parsed.level)
        ? (parsed.level as Level)
        : 'fact'
      const importance = Math.round(importanceRaw)
      const subcategory =
        level === 'project' && typeof parsed.subcategory === 'string' && (PROJECT_SUBCATEGORIES as readonly string[]).includes(parsed.subcategory)
          ? (parsed.subcategory as ProjectSubcategory)
          : null
      const goal = typeof parsed.goal === 'string' && parsed.goal.trim() ? parsed.goal.trim() : null
      const corrected = coerceBoolean(parsed.corrected) ? 1 : 0

      const workspace = workspaceOf(exec)
      if (!workspace) throw new Error('memory_remember: 无法确定工作区（会话无 cwd）——记忆工具需在有工作区 cwd 的会话内调用，外部/无会话调用链不受支持（#94）')
      const db = getDb(workspace, dir)
      const source_session = sessionIdOf(exec)
      // 锚定当前 project：带 project 参数的 memory 调用更新会话状态（命中检索用它）；"全局"与多项目（逗号分隔）不锚定。
      if (project && !isGlobalProject(project) && !project.includes(',')) setCurrentProject(workspace, source_session ?? 'unknown', project, dir)
      // 别名登记（别名层）：与记忆写入解耦，即使本条被合并也照样登记。
      let aliasAdded = 0
      if (parsed.aliases !== undefined) {
        const raw = typeof parsed.aliases === 'string' ? parseAliasList(parsed.aliases) : Array.isArray(parsed.aliases) ? parsed.aliases : []
        const list = raw.map((x) => String(x)).filter((x) => x.trim().length > 0)
        const entity = typeof parsed.entity === 'string' && parsed.entity.trim().length > 0 ? parsed.entity.trim() : (keywords[0] ?? '')
        if (entity.length > 0 && list.length > 0) aliasAdded = db.addAliases(entity, list)
      }
      // 场景/六槽位（评测 o051i）：只收非空字符串，整条没给就不建行。
      const sceneIn = typeof (parsed as { scene?: unknown }).scene === 'string' && (parsed as { scene: string }).scene.trim()
        ? (parsed as { scene: string }).scene.trim()
        : undefined
      const slotsRaw = (parsed as { slots?: unknown }).slots
      const slotsIn = slotsRaw !== undefined && slotsRaw !== null && typeof slotsRaw === 'object' && !Array.isArray(slotsRaw)
        ? (slotsRaw as Record<string, unknown>)
        : undefined
      const slotText = (k: string): string | undefined => {
        const v = slotsIn?.[k]
        return typeof v === 'string' && v.trim() ? v.trim() : undefined
      }
      const slotValues = sceneIn !== undefined || slotsIn !== undefined
        ? { scene: sceneIn, voice: slotText('voice'), who: slotText('who'), where: slotText('where'), when: slotText('when'), mood: slotText('mood'), prop: slotText('prop'), action: slotText('action') }
        : undefined
      // 写侧闸（2026-12-08，评测 o051i）：只回提示、不阻断写入——写记忆的人（模型）
      // 最容易漏的两件事：一章多场景却只写一条、正文有对话却没标归属（voice）。
      const writeWarns: string[] = []
      if (level === 'topic' && (sceneIn === undefined || sceneIn === '')) {
        writeWarns.push('topic 未给 scene：若本章包含多个场景（如不同地点/时间段），请按场景各写一条，别把整章塞进一条。')
      }
      if (/[「」“”]|(?:说|问|答|喊|道)[：:]/.test(content) && slotValues?.voice === undefined) {
        writeWarns.push('正文像有对话，但没填 slots.voice：请标注这句话是谁说的（叙述者推断就写「叙述者」），否则检索时分不清角色发言与旁白推断。')
      }

      // #126 写入侧：高频词做关键词会让该记忆「任何相关话题都蹭得到」（token 面铺得
      // 开），读侧门槛拦不住（#126 第 6 节：过滤式之后仍留下的无关注入全是这类）——
      // 写入时按库内 df 提醒，从源头掐。阈值 3%：报告人实测「测试」6.8%/「交接」5.3%
      // 均无关、「重启」2.9% 沾边；小库（<50 条）df 噪音大，不提示。fail-open。
      let dfHint = ''
      try {
        const total = db.activeSearchableCount()
        if (total >= 50) {
          const hot = keywords
            .map((k) => ({ k, df: db.keywordDf(k) }))
            .filter((x) => x.df / total >= 0.03)
            .sort((a, b) => b.df - a.df)
          if (hot.length > 0) {
            dfHint = `⚠️ 关键词「${hot.slice(0, 3).map((x) => `${x.k}（库内 ${Math.round((x.df / total) * 100)}%）`).join('、')}」过于通用，命中注入容易字面撞车，建议改用更具体的词。`
          }
        }
      } catch { /* 提示失败不阻塞写入 */ }

      // 去重：同 level 找相似条目 → 合并更新。只认 active（#99）：archived/stale 是
      // 被 dream/用户有意降档的条目，新内容合进去会继承隐藏状态、注入检索都不可见
      // （=新记忆被吞）；想复活归档条目走 memory_update 显式操作。
      const editCtx = editContextOf(exec, workspace, dir)
      const existing = db.list(level, { status: 'active' })
      let merged: MemoryRow | undefined
      for (const r of existing) {
        if (similarity(r.content, content) >= DEDUP_THRESHOLD) {
          merged = r
          break
        }
      }
      // 语义去重（#semantic）：bigram 只看字面，「换个说法写同一件事」永远合不掉，
      // 库里的重复就是这样攒出来的。语义开着时再补一遍向量比对（双高门槛：
      // 余弦 ≥0.95 且字面 ≥0.5），失败静默退回纯字面。
      if (merged === undefined && semanticOn() && existing.length > 0) {
        const semIndex = reco.semanticIndex?.(workspace)
        if (semIndex !== undefined) {
          try {
            const docsForSem = existing.map((r) => ({ id: r.id, title: r.title, content: r.content, keywords: r.keywords }))
            await semIndex.ensureIndexed(docsForSem)
            const vector = await semIndex.embedRaw(semanticTextOf({ title: null, content, keywords }))
            if (vector !== undefined) {
              const near = semIndex.search(vector, existing.map((r) => r.id), existing.length)
              for (const candidate of near) {
                if (candidate.score < SEMANTIC_DEDUP_SCORE) break
                const row = existing.find((r) => r.id === candidate.id)
                if (row === undefined) continue
                if (similarity(row.content, content) < SEMANTIC_DEDUP_LITERAL) continue
                merged = row
                break
              }
            }
          } catch (error) {
            console.error('[meow-memory] 写入侧语义去重失败，退回纯字面判重：', error instanceof Error ? error.message : String(error))
          }
        }
      }
      // 精排判重（#rerank）：余弦 0.90~0.95 段真重复与「同主题的另一件事」混在一起，
      // 换个说法写同一件事时余弦常落在这一段、字面又远不到 SEMANTIC_DEDUP_LITERAL，
      // 于是永远合不掉——库里的重复就是这样一条条攒出来的。精排直接判「这两段话讲的
      // 是不是同一件事」，实测分布彻底分开（真重复 0.998 / 无关 0.015），故再用它兜一遍。
      // 必须双向各打一次取较小值（单向会把「单侧蕴含」判成重复）；任何失败 fail-open。
      if (merged === undefined && semanticOn() && existing.length > 0) {
        const semIndex = reco.semanticIndex?.(workspace)
        if (semIndex !== undefined && typeof semIndex.rerankAvailable === 'function' && semIndex.rerankAvailable()) {
          try {
            const vector = await semIndex.embedRaw(semanticTextOf({ title: null, content, keywords }))
            if (vector !== undefined) {
              const near = semIndex.search(vector, existing.map((r) => r.id), existing.length)
              const shortlist = near
                .filter((candidate) => candidate.score >= RERANK_DEDUP_PREFILTER)
                .slice(0, RERANK_DEDUP_CANDIDATES)
                .map((candidate) => existing.find((r) => r.id === candidate.id))
                .filter((r): r is MemoryRow => r !== undefined)
              for (const row of shortlist) {
                const mine = [row.title ?? '', (row.keywords ?? []).join(' '), row.content].filter((s) => s.trim().length > 0).join('\n')
                const theirs = [null, keywords.join(' '), content].filter((s): s is string => typeof s === 'string' && s.trim().length > 0).join('\n')
                const forward = await semIndex.rerank(mine, [theirs])
                if (forward === undefined) break
                const backward = await semIndex.rerank(theirs, [mine])
                if (backward === undefined) break
                const score = Math.min(forward[0] ?? 0, backward[0] ?? 0)
                if (score >= rerankDedupOf()) {
                  merged = row
                  break
                }
              }
            }
          } catch (error) {
            console.error('[meow-memory] 写入侧精排判重失败，退回前一阶段判定：', error instanceof Error ? error.message : String(error))
          }
        }
      }
      if (merged) {
        const patch: MemoryPatch = {
          content,
          importance: Math.max(merged.importance, importance),
        }
        if (project && (level === 'project' || level === 'fact' || level === 'lesson' || level === 'topic' || level === 'rules')) patch.project = project
        if (subcategory && level === 'project') patch.subcategory = subcategory
        if (goal && level === 'topic') patch.goal = goal
        if (level === 'lesson' && corrected) patch.corrected = 1
        patch.keywords = keywords // 显式关键词才覆盖合并目标（能走到这里说明关键词非空）
        // editHistory（建议三）：合并=内容被本会话本轮的话改写，出处事件追加进历史
        if (editCtx) patch.editHistory = appendEditEvent(merged.editHistory_infoFrom, editEventOf(editCtx, 'remember'))
        db.update(level, merged.id, patch)
        // 写痕迹（v0.23.0）：合并落库也记入 written——压缩重注入第三块回放本会话写过的记忆。
        markWritten(workspace, source_session ?? 'unknown', [merged.id], dir)
        if (slotValues !== undefined) db.setSlots(merged.id, slotValues)
        // 读回合并后的实际存储结果（关键词等），让模型知道最终落库形态。
        const after = db.findById(merged.id)?.row
        // 合并也算改写了这条的内容/关键词 → 当场重算向量（否则语义路还拿旧文本比）
        if (semanticOn() && after !== undefined) await persistVector(reco.semanticIndex?.(workspace), after)
        return {
          ok: true,
          id: merged.id,
          level,
          merged: true,
          keywords: after?.keywords ?? merged.keywords,
          ...(dfHint ? { dfHint } : {}),
          ...(aliasAdded > 0 ? { aliases: aliasAdded } : {}),
          ...(after?.project ? { project: after.project } : {}),
          ...(writeWarns.length > 0 ? { warn: writeWarns } : {}),
        }
      }

      const row = db.insert({
        level,
        content,
        project,
        subcategory,
        goal,
        importance,
        corrected,
        keywords,
        source_session,
        // editHistory（建议三）：出生事件（拿不到坐标则整列 null）
        ...(editCtx ? { editHistory_infoFrom: editEventOf(editCtx, 'remember') } : {}),
      })
      if (slotValues !== undefined) db.setSlots(row.id, slotValues)
      // 写痕迹（v0.23.0）：新建落库记入 written——压缩重注入第三块回放本会话写过的记忆。
      markWritten(workspace, source_session ?? 'unknown', [row.id], dir)
      // 写后即编码：新建的这条当场进向量表，不必等下一次检索补（见 persistVector 注释）
      if (semanticOn()) await persistVector(reco.semanticIndex?.(workspace), row)
      return {
        ok: true,
        id: row.id,
        level,
        merged: false,
        keywords: row.keywords,
        ...(dfHint ? { dfHint } : {}),
        ...(row.project ? { project: row.project } : {}),
        ...(aliasAdded > 0 ? { aliases: aliasAdded } : {}),
        ...(writeWarns.length > 0 ? { warn: writeWarns } : {}),
      }
    },
    presentCall(args: unknown): { card: 'generic'; title: string; kind: 'write' } {
      const parsed = args as { content?: unknown }
      const preview = typeof parsed.content === 'string' ? parsed.content.slice(0, 40) : ''
      return { card: 'generic', title: `memory_remember: ${preview}`, kind: 'write' }
    },
  }
}

function searchTool(dir: string, reco: RecallOptions = {}): ToolDefinition {
  // 混合召回是活配置：每次检索现读（设置页改了立即生效，不必重挂插件）。
  const hybrid = (): boolean => reco.hybridRecall?.() === true
  const rrfKOf = (): number | undefined => reco.rrfK?.()
  // 语义召回同样走活配置：开关关着的时候一条代码都不跑（不 spawn 子进程）。
  const semanticOn = (): boolean => reco.semanticRecall?.() === true
  const semanticMinOf = (): number => {
    const value = reco.semanticMinScore?.()
    return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1 ? value : 0.45
  }
  // 精排也走活配置；模型没配好时 rerankAvailable() 为 false，直接跳过（不加载第二套模型）。
  const rerankOn = (): boolean => reco.rerankRecall?.() === true
  const rerankTopOf = (): number => {
    const value = reco.rerankTopN?.()
    return typeof value === 'number' && Number.isFinite(value) && value >= 1 ? Math.min(50, Math.round(value)) : 8
  }
  const rerankMinOf = (): number => {
    const value = reco.rerankMinScore?.()
    return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1 ? value : 0.5
  }
  return {
    name: 'memory_search',
    description: T('memory_search.description'),
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['query'],
      properties: {
        query: { type: 'string', description: T('memory_search.param.query') },
        level: { type: 'string', description: T('memory_search.param.level') },
        project: { type: 'string', description: T('memory_search.param.project') },
        status: { type: 'string', description: T('memory_search.param.status') },
        days: { type: 'integer', minimum: 1, maximum: 3650, description: T('memory_search.param.days') },
        k: { type: 'integer', minimum: 1, maximum: 50, default: 10, description: T('memory_search.param.k') },
        content_max: { type: 'integer', minimum: 0, maximum: 5000, default: 300, description: T('memory_search.param.content_max') },
        explain: { type: 'boolean', default: false, description: T('memory_search.param.explain') },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['note', 'hits'],
        properties: {
          note: { type: 'string', description: T('memory_search.out.note') },
          hits: {
            type: 'array',
            items: {
              type: 'object',
              additionalProperties: false,
              required: ['id', 'level'],
              properties: {
                id: { type: 'string', description: T('memory_search.out.hits.id') },
                level: { type: 'string' },
                title: { type: 'string' },
                content: { type: 'string' },
                keywords: { type: 'array', items: { type: 'string' }, description: T('memory_search.out.hits.keywords') },
                project: { type: 'string', description: T('memory_search.out.hits.project') },
                score: { type: 'number' },
                scene: { type: 'string', description: '场景名（有槽位时才有值）' },
                updated_at: { type: 'number', description: T('memory_search.out.hits.updated_at') },
                explain: {
                  type: 'object',
                  additionalProperties: false,
                  required: ['bm25', 'importance', 'recencyWeight', 'status'],
                  properties: {
                    bm25: { type: 'number', description: T('memory_search.out.hits.explain') },
                    importance: { type: 'number' },
                    recencyWeight: { type: 'number' },
                    status: { type: 'string' },
                    routeBm25: { type: 'number', description: T('memory_search.out.hits.explain.route') },
                    routePrf: { type: 'number' },
                    routeHeat: { type: 'number' },
                    rrf: { type: 'number' },
                    decay: { type: 'number' },
                    semantic: { type: 'number' },
                    rerank: { type: 'number', description: T('memory_search.out.hits.explain.rerank') },
                  },
                },
              },
            },
          },
        },
      },
      render: (_args, value) => {
        const v = value as { note?: string; hits?: Array<{ id?: string; level?: string; content?: string; keywords?: unknown; project?: string | null; updated_at?: number | null; score?: number; scene?: string; explain?: { bm25?: number; importance?: number; recencyWeight?: number; status?: string } }> }
        const lines = [String(v.note ?? '')]
        for (const h of v.hits ?? []) {
          // 检索元数据视图：归属 + id + 相对时间 + 关键词（无关键词回退原文开头）；原文内容不显示。
          const kw = (Array.isArray(h.keywords) ? h.keywords : []).filter((x): x is string => typeof x === 'string' && x.length > 0)
          const about = kw.length > 0 ? kw.join(', ') : `${String(h.content ?? '').slice(0, 40)}…`
          // 归属显示：'全局'=真全局；null=未标记（可能是数据 bug）；多值 join '/'（如 dsh/femo）。
          const proj = `${projectLabel(h.project)} : ${String(h.level ?? '')}`
          const rel = relativeTime(h.updated_at ?? null)
          const sc = ` score=${String(Math.round((typeof h.score === 'number' && Number.isFinite(h.score) ? h.score : 0) * 100) / 100)}`
          const sceneTag = typeof (h as { scene?: string }).scene === 'string' && (h as { scene: string }).scene ? ` [场景:${(h as { scene: string }).scene}]` : ''
          lines.push(`[${proj}] [${String(h.id ?? '')}] [${rel}]${sc}${sceneTag} 关于：${about}`)
          // explain=true（#51/#79）：分项得分追加一行。宿主把 render 产物作为工具结果
          // content 喂给模型（dsh-tools createSuccessResult）——只进结构化字段不渲染
          // 等于对模型不可见（#79 的报告即因此误判功能缺失）。
          const ex = h.explain
          if (ex !== undefined) {
            // 混合召回打开时（rrf 有值）额外透出三路名次与衰减权重，便于排查"为什么排这"。
            const route = ex.rrf === undefined ? '' : ` route(bm25/prf/heat)=${String(ex.routeBm25 ?? 0)}/${String(ex.routePrf ?? 0)}/${String(ex.routeHeat ?? 0)} rrf=${String(Math.round((ex.rrf ?? 0) * 1000) / 1000)} decay=${String(Math.round((ex.decay ?? 1) * 1000) / 1000)}`
            const semValue = (ex as { semantic?: number }).semantic
            const sem = semValue === undefined ? '' : ` semantic=${String(Math.round(semValue * 1000) / 1000)}`
            const rrValue = (ex as { rerank?: number }).rerank
            const rr = rrValue === undefined ? '' : ` rerank=${String(Math.round(rrValue * 1000) / 1000)}`
            lines.push(`  bm25=${String(ex.bm25 ?? 0)} importance=${String(ex.importance ?? 0)} recencyWeight=${String(ex.recencyWeight ?? 1)} status=${String(ex.status ?? 'active')} score=${String(h.score ?? 0)}${route}${sem}${rr}`)
          }
        }
        return lines.map((t) => ({ type: 'text' as const, text: t }))
      },
    },
    async execute(args: unknown, exec: ToolRunContext) {
      refuseOrThrow('read', exec)
      const parsed = args as { query?: unknown; level?: unknown; project?: unknown; status?: unknown; days?: unknown; k?: unknown; content_max?: unknown; explain?: unknown }
      const explain = parsed.explain === true
      const query = typeof parsed.query === 'string' ? parsed.query.trim() : ''
      if (!query) throw new Error('memory_search: query 必填且不能为空（例：{"query": "关键词"}）；浏览项目全貌请用 memory_project')
      const workspace = workspaceOf(exec)
      if (!workspace) throw new Error('memory_search: 无法确定工作区（会话无 cwd）——记忆工具需在有工作区 cwd 的会话内调用，外部/无会话调用链不受支持（#94）')
      const db = getDb(workspace, dir)
      const sessionId = sessionIdOf(exec)
      const seen = readSeen(workspace, sessionId ?? 'unknown', dir)
      // project/status 支持逗号多选（OR 语义，用户拍板 2026-08-19）。
      const projectList = typeof parsed.project === 'string' && parsed.project.trim()
        ? parsed.project.split(',').map((s) => s.trim()).filter((s) => s.length > 0)
        : []
      const project = projectList.length > 0 ? projectList : null
      // 锚定当前 project（命中检索限定"全局+当前项目"）；单值才锚定，"全局"不锚定。
      if (projectList.length === 1 && !isGlobalProject(projectList[0])) setCurrentProject(workspace, sessionId ?? 'unknown', projectList[0], dir)
      const statusList = typeof parsed.status === 'string' && parsed.status.trim()
        ? parsed.status.split(',').map((s) => s.trim()).filter((s) => s.length > 0)
        : []
      const status = statusList.length > 0 ? statusList : null
      const daysRaw = coerceNumber(parsed.days)
      const days = daysRaw !== undefined && daysRaw > 0 ? daysRaw : null
      const kRaw = coerceNumber(parsed.k)
      const k = kRaw !== undefined ? Math.max(1, Math.min(50, Math.round(kRaw))) : 10
      const cmRaw = coerceNumber(parsed.content_max)
      const contentMax = cmRaw !== undefined ? Math.max(0, Math.min(5000, Math.round(cmRaw))) : 300

      const levels: Level[] = typeof parsed.level === 'string' && parsed.level.trim()
        ? parsed.level.split(',').map((s) => s.trim()).filter((s): s is Level => (LEVELS as readonly string[]).includes(s))
        : (['fact', 'lesson', 'topic', 'rules'] as Level[])
      const rows = levels.flatMap((lv) => {
        // 'all' = 不过滤 → 全量直出（#68：listSearchable 只出 active+todo-stale，
        // archived 在 db 层就被滤掉，"all" 名不符实）。单一非默认 status → db 层过滤；
        // 多选 → 全量取出后 filterSearchable 过滤；默认 active（+todo stale）。
        if (statusList.includes('all')) return db.list(lv)
        if (statusList.length === 1 && statusList[0] !== 'active') return db.list(lv, { status: statusList[0] as MemoryRow['status'] })
        if (statusList.length > 1) return db.list(lv)
        return db.listSearchable(lv)
      })
      // 查询参数过滤（project/status/days）；不再预排除已见/本 session 建立的记忆。
      const filtered = filterSearchable(rows, { project, status, days })
      const byId = new Map(filtered.map((r) => [r.id, r]))
      // 场景/槽位参与词面匹配（不进正文：正文是给人读的原文，槽位是给检索用的字段）。
      const slotMap = db.allSlots()
      const slotWords = (id: string): string[] => {
        const s = slotMap.get(id)
        if (s === undefined) return []
        return [s.scene, s.voice, s.who, s.where, s.when, s.mood, s.prop, s.action].filter((x): x is string => typeof x === 'string' && x.length > 0)
      }
      const docs = filtered.map((r) => ({
        id: r.id,
        level: r.level,
        title: r.title,
        content: r.content,
        keywords: r.keywords.concat(slotWords(r.id)),
        importance: r.importance,
        created_at: r.created_at,
        updated_at: r.updated_at,
        last_accessed_at: r.last_accessed_at, // #91：衰减按最后使用时间
        hit_count: r.hit_count ?? 0, // 混合召回热度路的输入
      }))
      // 全量排名（分高到低）后分段选取（用户拍板 2026-08-19）：
      //   前 5 条无脑取（不排除任何记忆，含已见/本 session 建立的）；
      //   第 6 名起逐个往下，绕开已见（injected+searched）的记忆补足，保证新信息。
      const aliasExpanded = expandQueryByAliases(query, db.allAliases())
      let ranked: RankedHit[] = search(aliasExpanded, docs, { k: docs.length, explain, hybrid: hybrid(), rrfK: rrfKOf() })
      // 语义召回（第三路）：把查询与候选记忆都编码成向量、余弦排名后与词法名次做
      // RRF 融合——解决「意思一样、用词完全不同」。任何环节失败都退化为纯词法，
      // 绝不让检索本身失败（模型未下载/子进程崩了也要能搜）。
      const semIndex = semanticOn() ? reco.semanticIndex?.(workspace) : undefined
      // 语义路的失败原因必须可见：它被 catch 兜住后检索照样成功，若不留痕，
      // 「开关开着却一直没生效」只能靠猜（#202 曾因此白查两轮）。
      let semanticState: string | undefined = semanticOn() ? (semIndex === undefined ? 'no-index' : 'ready') : undefined
      if (semIndex !== undefined && docs.length > 0) {
        try {
          // 增量补编码：只处理还没有向量（或占比预算内能处理完）的条目，不阻塞检索。
          await semIndex.ensureIndexed(docs)
          const queryVector = await semIndex.embedQuery(query)
          if (queryVector !== undefined) {
            const semantic: SemanticRank[] = semIndex.search(queryVector, docs.map((d) => d.id), docs.length)
            ranked = fuseRankings(ranked, semantic, {
              rrfK: rrfKOf() ?? 60,
              k: docs.length,
              minSemantic: semanticMinOf(),
              pool: docs,
            })
            semanticState = `ok/${semantic.length}`
          } else {
            semanticState = 'no-query-vector'
          }
        } catch (error) {
          semanticState = `error:${error instanceof Error ? error.message : String(error)}`
          console.error('[meow-memory] 语义召回失败，本次退化为纯词法检索：', semanticState)
        }
      }
      // 精排（rerank）：余弦/Bm25 只能判「整体像不像」，判不了「这段话到底有没有回答
      // 这个问题」——实测余弦前 4 名差距常只有 0.01~0.12，跑偏的 top1 与正确的差
      // 两三名。交叉编码把（问题 × 候选）成对喂进 reranker 再打分，实测前 3 名差距
      // 拉开到 0.1~0.59，跑偏条目被挤下去。
      // 只重排前 rerankTopN 条，且**只调顺序不删条目**：精排也会错，删了就彻底没了。
      let rerankState: string | undefined
      if (rerankOn() && semIndex !== undefined && semIndex.rerankAvailable() && ranked.length > 0) {
        try {
          const head = ranked.slice(0, rerankTopOf())
          const passages = head.map((h) => {
            const row = byId.get(h.id)
            const kw = (row?.keywords ?? []).join(' ')
            // 精排看的是「这段正文能不能回答问题」，关键词是人写的摘要，一并给上。
            return [h.title ?? '', kw, h.content].filter((s) => s.trim().length > 0).join('\n')
          })
          const scores = await semIndex.rerank(query, passages)
          if (scores === undefined) {
            rerankState = 'unavailable'
          } else {
            // 置信分 ≥ 门槛的排前面（内部按分数降序），其余保持原融合顺序整体后移。
            const confident: RankedHit[] = []
            const rest: RankedHit[] = []
            head.forEach((hit, index) => {
              const score = scores[index] ?? 0
              hit.explain = { ...(hit.explain ?? { bm25: 0, importance: 0, recencyWeight: 1, score: 0 }), rerank: Math.round(score * 1000) / 1000 }
              if (score >= rerankMinOf()) confident.push(hit)
              else rest.push(hit)
            })
            confident.sort((a, b) => (b.explain?.rerank ?? 0) - (a.explain?.rerank ?? 0))
            ranked = [...confident, ...rest, ...ranked.slice(head.length)]
            rerankState = `ok/${head.length}`
          }
        } catch (error) {
          rerankState = `error:${error instanceof Error ? error.message : String(error)}`
          console.error('[meow-memory] 精排失败，本次保留融合顺序：', rerankState)
        }
      }
      const blindCount = Math.min(5, k)
      const blind = ranked.slice(0, blindCount)
      const fresh: RankedHit[] = []
      for (const h of ranked.slice(blindCount)) {
        if (fresh.length >= k - blindCount) break
        if (seen.has(h.id)) continue
        fresh.push(h)
      }
      const hits = [...blind, ...fresh]
      for (const h of hits) db.bumpHit(h.level as Level, h.id)
      markSearched(workspace, sessionId ?? 'unknown', hits.map((h) => h.id), dir)
      // 按记忆时间戳（updated_at）重排：旧→新；null 视为最旧（从未封存/更新）。
      const reordered = [...hits].sort((a, b) => (a.updated_at ?? 0) - (b.updated_at ?? 0))
      const BASE_NOTE = '如果冲突，以最新的为准。时间戳较旧的条目可作为事情发展过程的参考。如果你确实需要更多细节，可以直接去聊天记录里搜索相关关键词。'
      // 零命中 + 未显式传 level（#79 顺带）：默认范围不含 soul/user（它们每会话首轮
      // 全量注入、不参与关键词检索）——现场极易误判成"库是空的"，补一句排查指引。
      const explicitLevels = typeof parsed.level === 'string' && parsed.level.trim().length > 0
      const baseNote = hits.length === 0 && !explicitLevels
        ? `${BASE_NOTE}本次零命中：默认检索范围是 fact/lesson/topic/rules，soul 与 user 层不参与关键词检索（要查它们请显式传 level，如 {"level":"soul,user"}）；若记忆库刚启用，也可能确实还没有可检索的记忆。`
        : BASE_NOTE
      // 语义召回开着却没跑成时，把状态直接写在返回里——否则只能靠翻日志猜
      // （logger.warn 不落盘，#202 因此白查两轮）。
      const semanticBroken = semanticState !== undefined && !semanticState.startsWith('ok/') && semanticState !== 'ready'
      const rerankBroken = rerankState !== undefined && !rerankState.startsWith('ok/')
      const brokenParts: string[] = []
      if (semanticBroken) brokenParts.push(`语义召回未生效：${semanticState}`)
      if (rerankBroken) brokenParts.push(`精排未生效：${rerankState}`)
      const note = explain && brokenParts.length > 0 ? `${baseNote}（${brokenParts.join('；')}；本次排序仅含已生效的那几路）` : baseNote
      return {
        note,
        hits: reordered.map((h) => {
          const row = byId.get(h.id)
          return {
            id: h.id,
            level: h.level,
            title: h.title ?? '',
            content: contentMax > 0 ? h.content.slice(0, contentMax) : h.content,
            keywords: row?.keywords ?? [],
            project: row?.project ?? '',
            score: Math.round((typeof h.score === 'number' && Number.isFinite(h.score) ? h.score : 0) * 100) / 100,
            scene: slotMap.get(h.id)?.scene ?? '',
            updated_at: h.updated_at ?? 0,
            // 可解释检索（#51）：explain=true 时附分项得分。状态过滤是检索前的二值
            // 过滤、不进打分——这里补 status 字段让分解完整。
            ...(explain
              ? {
                  explain: {
                    bm25: h.explain?.bm25 ?? 0,
                    importance: row?.importance ?? 0,
                    recencyWeight: h.explain?.recencyWeight ?? 1,
                    status: row?.status ?? 'active',
                    // 混合召回三路分解（开关关闭时 hybridSearch 不产出，这里也不输出）。
                    ...(h.explain?.rrf === undefined
                      ? {}
                      : {
                          routeBm25: h.explain.routeBm25 ?? 0,
                          routePrf: h.explain.routePrf ?? 0,
                          routeHeat: h.explain.routeHeat ?? 0,
                          rrf: h.explain.rrf,
                          decay: h.explain.decay ?? 1,
                        }),
                    // 语义路余弦分（语义召回关闭时不产出）。
                    ...(h.explain?.semantic === undefined ? {} : { semantic: h.explain.semantic }),
                    // 精排置信度（精排关闭/不可用时不产出）。
                    ...(h.explain?.rerank === undefined ? {} : { rerank: h.explain.rerank }),
                  },
                }
              : {}),
          }
        }),
      }
    },
    presentCall(args: unknown): { card: 'generic'; title: string; kind: 'read' } {
      const parsed = args as { query?: unknown }
      return { card: 'generic', title: `memory_search: ${String(parsed.query ?? '').slice(0, 40)}`, kind: 'read' }
    },
  }
}

function findSimilarTool(dir: string, reco: RecallOptions = {}): ToolDefinition {
  // 语义路（#semantic）：「这条记忆像哪几条」正是同义不同词最典型的场景——纯 bigram
  // 余弦对换个说法完全无感。开关关着时逐位等同旧行为（不 spawn、不查向量）。
  const semanticOn = (): boolean => reco.semanticRecall?.() === true
  const semanticMinOf = (): number => {
    const value = reco.semanticMinScore?.()
    return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1 ? value : 0.45
  }
  return {
    name: 'memory_find_similar',
    description: T('memory_find_similar.description'),
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['id'],
      properties: {
        id: { type: 'string', description: T('memory_find_similar.param.id') },
        k: { type: 'integer', minimum: 1, maximum: 20, default: 5, description: T('memory_find_similar.param.k') },
        content_max: { type: 'integer', minimum: 0, maximum: 5000, default: 200, description: T('memory_find_similar.param.content_max') },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['hits'],
        properties: {
          hits: {
            type: 'array',
            items: {
              type: 'object',
              additionalProperties: false,
              required: ['id', 'level', 'similarity'],
              properties: {
                id: { type: 'string' },
                level: { type: 'string' },
                title: { type: 'string' },
                content: { type: 'string' },
                similarity: { type: 'number', description: T('memory_find_similar.out.hits.similarity') },
                // 语义召回开启时才有：与目标的余弦相似度（0~1）。词法相似度看不出
                // 「意思一样但用词不同」，这一列就是给它补的。
                semantic: { type: 'number', description: T('memory_find_similar.out.hits.semantic') },
              },
            },
          },
        },
      },
      render: (_args, value) => {
        const v = value as { hits?: Array<{ id?: string; level?: string; title?: string; content?: string; similarity?: number; semantic?: number }> }
        return (v.hits ?? []).map((h) => {
          // 语义分必须进 render：宿主把 render 产物作为工具结果喂给模型，
          // 只写进结构化字段等于模型看不见（#79 教训）。
          const sem = h.semantic === undefined ? '' : ` semantic=${(Math.round(Number(h.semantic) * 1000) / 1000)}`
          return {
            type: 'text' as const,
            text: `[${String(h.level ?? '')} ${String(h.id ?? '')}] 相似度 ${Number(h.similarity ?? 0).toFixed(3)}${sem} ${String(h.title ?? '')} ${String(h.content ?? '').slice(0, 80)}`,
          }
        })
      },
    },
    async execute(args: unknown, exec: ToolRunContext) {
      refuseOrThrow('read', exec)
      const parsed = args as { id?: unknown; k?: unknown; content_max?: unknown }
      const id = typeof parsed.id === 'string' ? parsed.id.trim() : ''
      if (!id) throw new Error('memory_find_similar: id 不能为空')
      const workspace = workspaceOf(exec)
      if (!workspace) throw new Error('memory_find_similar: 无法确定工作区（会话无 cwd）——记忆工具需在有工作区 cwd 的会话内调用，外部/无会话调用链不受支持（#94）')
      const db = getDb(workspace, dir)
      // #123：读路径歧义守卫（与 memory_update 同语义）——findById 前缀碰撞静默取
      // 首条（fact 排在 lesson 前，实测读错且不报错）。多命中 → 报错列全部候选完整 id。
      const matches = db.findByIdAll(id)
      if (matches.length === 0) throw new Error(`memory_find_similar: 未找到记忆 ${id.slice(0, 12)}`)
      if (matches.length > 1) {
        throw new Error(`memory_find_similar: 短 id "${id}" 唯一性不足，命中 ${matches.length} 条（${matches.map((m) => `${m.level}:${m.row.id}`).join('；')}），请改用完整 id`)
      }
      const found = matches[0]
      const sessionId = sessionIdOf(exec)
      const seen = readSeen(workspace, sessionId ?? 'unknown', dir)
      const kRaw = coerceNumber(parsed.k)
      const k = kRaw !== undefined ? Math.max(1, Math.min(20, Math.round(kRaw))) : 5
      const cmRaw = coerceNumber(parsed.content_max)
      const contentMax = cmRaw !== undefined ? Math.max(0, Math.min(5000, Math.round(cmRaw))) : 200

      const rows = LEVELS.flatMap((lv) => (lv === 'soul' || lv === 'user' ? [] : db.listSearchable(lv)))
      const candidates = rows.filter((r) => r.id !== found.row.id && !seen.has(r.id) && r.source_session !== sessionId)
      const docs = candidates.map((r) => ({
        id: r.id,
        level: r.level,
        title: r.title,
        content: r.content,
        keywords: r.keywords,
        importance: r.importance,
        created_at: r.created_at,
        updated_at: r.updated_at,
        last_accessed_at: r.last_accessed_at, // #91：衰减按最后使用时间
      }))
      const hits = findSimilar(found.row.content, docs, k)
      // 语义路（#semantic）：bigram 余弦只看字面，「意思一样、用词不同」一律 0 分。
      // 语义开启时把向量余弦并进同一份排序（RRF 名次融合），并把只在语义路出现、
      // 落在词法 top-K 之外的条目补进来——那正是用户要的「换个说法也能找回来」。
      let semanticList: SemanticRank[] = []
      const semIndex = semanticOn() ? reco.semanticIndex?.(workspace) : undefined
      if (semIndex !== undefined) {
        try {
          await semIndex.ensureIndexed(docs.map((d) => ({ id: d.id, title: d.title, content: d.content, keywords: d.keywords })))
          const targetVector = await semIndex.embedRaw(semanticTextOf({ title: found.row.title, content: found.row.content, keywords: found.row.keywords }))
          if (targetVector !== undefined) {
            const raw = semIndex.search(targetVector, docs.map((d) => d.id), docs.length)
            // 相对门槛：目标本身是个冷门条目时 top1 也低，此时不能用绝对门槛把整条路关死，
            // 也不能让一堆 0.4x 的弱相关条目借语义混进「相似条目」清单。
            const top1 = raw.length > 0 ? raw[0].score : 0
            const cutoff = Math.max(semanticMinOf(), top1 * 0.9)
            semanticList = raw.filter((s) => s.score >= cutoff)
          }
        } catch (error) {
          console.error('[meow-memory] memory_find_similar 语义路失败，退回纯字面相似度：', error instanceof Error ? error.message : String(error))
        }
      }
      const blended = (() => {
        if (semanticList.length === 0) return hits.map((h) => ({ ...h, semantic: undefined as number | undefined }))
        const semRank = new Map(semanticList.map((s, index) => [s.id, { rank: index + 1, score: s.score }]))
        const lexRank = new Map(hits.map((h, index) => [h.id, index + 1]))
        const byId = new Map(hits.map((h) => [h.id, h]))
        const docById = new Map(docs.map((d) => [d.id, d]))
        const ids = new Set<string>([...lexRank.keys(), ...semRank.keys()])
        const rows: Array<SimilarHit & { semantic?: number; _rrf: number }> = []
        for (const id of ids) {
          const base = byId.get(id) ?? (() => {
            const doc = docById.get(id)
            if (doc === undefined) return undefined
            return { id: doc.id, level: doc.level, title: doc.title, content: doc.content, similarity: 0 }
          })()
          if (base === undefined) continue
          const lr = lexRank.get(id)
          const sr = semRank.get(id)
          let rrf = 0
          if (lr !== undefined) rrf += 1 / (RRF_K + lr)
          if (sr !== undefined) rrf += SEM_WEIGHT / (RRF_K + sr.rank)
          rows.push({ ...base, semantic: sr === undefined ? undefined : Math.round(sr.score * 1000) / 1000, _rrf: rrf })
        }
        rows.sort((a, b) => b._rrf - a._rrf || b.similarity - a.similarity || (a.id < b.id ? -1 : 1))
        return rows.slice(0, k).map(({ _rrf, ...rest }) => rest)
      })()
      markSearched(workspace, sessionId ?? 'unknown', blended.map((h) => h.id), dir)
      return {
        hits: blended.map((h) => ({
          id: h.id,
          level: h.level,
          title: h.title ?? '',
          content: contentMax > 0 ? h.content.slice(0, contentMax) : h.content,
          similarity: h.similarity,
          ...(h.semantic === undefined ? {} : { semantic: h.semantic }),
        })),
      }
    },
    presentCall(args: unknown): { card: 'generic'; title: string; kind: 'read' } {
      const parsed = args as { id?: unknown }
      return { card: 'generic', title: `memory_find_similar: ${String(parsed.id ?? '').slice(0, 12)}`, kind: 'read' }
    },
  }
}

function readTool(dir: string): ToolDefinition {
  return {
    name: 'memory_read',
    description: T('memory_read.description'),
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['id'],
      properties: {
        id: { type: 'string', description: T('memory_read.param.id') },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['found'],
        properties: {
          found: { type: 'boolean' },
          ambiguous: {
            type: 'array',
            items: {
              type: 'object',
              additionalProperties: false,
              required: ['id', 'level'],
              properties: {
                id: { type: 'string' },
                level: { type: 'string' },
                title: { type: 'string' },
              },
            },
          },
          id: { type: 'string' },
          level: { type: 'string' },
          title: { type: 'string' },
          content: { type: 'string' },
          importance: { type: 'number' },
          status: { type: 'string' },
          keywords: { type: 'array', items: { type: 'string' } },
          project: { type: 'string' },
          goal: { type: 'string' },
          corrected: { type: 'boolean' },
          scene: { type: 'string', description: '场景名（无槽位时为空串）' },
          slots: {
            type: 'object',
            description: '六槽位；未记录的槽位不出现',
            properties: {
              scene: { type: 'string' },
              voice: { type: 'string' },
              who: { type: 'string' },
              where: { type: 'string' },
              when: { type: 'string' },
              mood: { type: 'string' },
              prop: { type: 'string' },
              action: { type: 'string' },
            },
          },
          created_at: { type: 'number' },
          updated_at: { type: 'number' },
          editHistory_infoFrom: { type: 'string' },
        },
      },
      render: (_args, value) => {
        const v = value as { found?: boolean; ambiguous?: Array<{ id?: string; level?: string; title?: string }>; level?: unknown; title?: unknown; content?: unknown; status?: unknown; project?: unknown; goal?: unknown; editHistory_infoFrom?: unknown }
        const hint = '如果你确实需要更多细节，可以直接去聊天记录里搜索相关关键词。'
        if (!v.found) return [{ type: 'text' as const, text: `未找到该记忆。${hint}` }]
        if (Array.isArray(v.ambiguous) && v.ambiguous.length > 0) {
          // #123：短 id 前缀碰撞时不猜内容（读错且不报错是本次最危险的一点）——只回
          // 全部候选完整 id，模型改用完整 id 重读（不必再跑 search）。
          return [{ type: 'text' as const, text: `短 id 命中 ${v.ambiguous.length} 条记忆（前缀碰撞），本回执不含猜测内容——请改用以下完整 id 重读：${v.ambiguous.map((a) => `[${String(a.level ?? '')}:${String(a.id ?? '')}]`).join('、')}` }]
        }
        const parts = [`[${String(v.level ?? '')}:${String((v as { id?: unknown }).id ?? '')}] ${String(v.title ?? '')}（${String(v.status ?? '')}）`]
        if (v.project) parts.push(`项目：${String(v.project)}`)
        if (v.goal) parts.push(`目标：${String(v.goal)}`)
        if (typeof v.editHistory_infoFrom === 'string' && v.editHistory_infoFrom.length > 0) parts.push(`editHistory: ${v.editHistory_infoFrom}`)
        const sl = (v as { slots?: Record<string, string | undefined> }).slots
        if (sl !== undefined) {
          const order: Array<[string, string]> = [['voice', '谁说'], ['who', '谁'], ['where', '哪里'], ['when', '何时'], ['mood', '情绪'], ['prop', '道具'], ['action', '做啥']]
          const body = order.filter(([k]) => typeof sl[k] === 'string' && sl[k] !== '').map(([k, label]) => `${label}=${String(sl[k])}`)
          if (typeof (v as { scene?: string }).scene === 'string' && (v as { scene: string }).scene !== '') parts.push(`场景：${String((v as { scene: string }).scene)}`)
          if (body.length > 0) parts.push(`槽位：${body.join('；')}`)
        }
        parts.push(String(v.content ?? ''))
        parts.push(hint)
        return [{ type: 'text' as const, text: parts.join('\n') }]
      },
    },
    async execute(args: unknown, exec: ToolRunContext) {
      refuseOrThrow('read', exec)
      const parsed = args as { id?: unknown }
      const id = typeof parsed.id === 'string' ? parsed.id.trim() : ''
      if (!id) throw new Error('memory_read: id 不能为空')
      const workspace = workspaceOf(exec)
      if (!workspace) throw new Error('memory_read: 无法确定工作区（会话无 cwd）——记忆工具需在有工作区 cwd 的会话内调用，外部/无会话调用链不受支持（#94）')
      const db = getDb(workspace, dir)
      // #123 读路径歧义处理：findById 前缀碰撞静默取首条（fact 排在 lesson 前，实测
      // 读错且不报错）是 #123 最危险的一点。多命中 → 不猜内容：只回全部候选完整 id
      //（模型改用完整 id 重读，不必再跑 search）；单命中/完整 id → 原样返回。
      const matches = db.findByIdAll(id)
      if (matches.length === 0) return { found: false }
      if (matches.length > 1) {
        return {
          found: true,
          ambiguous: matches.map((m) => ({ id: m.row.id, level: m.level, title: m.row.title ?? '' })),
        }
      }
      const { row } = matches[0]
      // 查阅留痕（v0.17.0）：dream 第一轮清单的"查阅过"源（memory_project 全景不标记，第三轮专门复查）。
      markAccessed(workspace, sessionIdOf(exec) ?? 'unknown', [row.id], dir)
      return {
        found: true,
        id: row.id,
        level: row.level,
        title: row.title ?? '',
        content: row.content,
        importance: row.importance,
        status: row.status,
        keywords: row.keywords,
        project: row.project ?? '',
        goal: row.goal ?? '',
        corrected: row.corrected === 1,
        scene: db.slotsOf(row.id)?.scene ?? '',
        // 槽位只回有值的键：undefined 会被宿主判成「not lossless JSON」整条结果作废
        slots: Object.fromEntries(Object.entries(db.slotsOf(row.id) ?? {}).filter(([, v]) => typeof v === 'string' && v.length > 0)),
        created_at: row.created_at,
        updated_at: row.updated_at,
        ...(row.editHistory_infoFrom ? { editHistory_infoFrom: row.editHistory_infoFrom } : {}),
      }
    },
    presentCall(args: unknown): { card: 'generic'; title: string; kind: 'read' } {
      const parsed = args as { id?: unknown }
      return { card: 'generic', title: `memory_read: ${String(parsed.id ?? '').slice(0, 16)}`, kind: 'read' }
    },
  }
}

/** 待审队列总开关：默认开；`MEOW_PENDING_GATE=0` 可临时关掉（回归/排障用）。 */
function dreamPendingGate(): boolean {
  return process.env.MEOW_PENDING_GATE !== '0'
}

/** 整理轮的待审队列：dream 攒下的破坏性改动（归档/完结/合并）在这里排队，等用户批准。 */
function pendingTool(dir: string): ToolDefinition {
  const titleOf = (payload: string | null): string => {
    try {
      const p = JSON.parse(payload ?? '{}') as { title?: unknown }
      return typeof p.title === 'string' ? p.title : ''
    } catch {
      return ''
    }
  }
  return {
    name: 'memory_pending',
    description: '查看整理轮（dream）攒下的待审改动，或批准/驳回它们。dream 不再直接归档或合并记忆：破坏性动作先进队列，approve 才落库，reject 只清队列、库不变。不带 action = 查看。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        action: { type: 'string', enum: ['list', 'approve', 'reject'], description: 'list=查看（默认）；approve=批准并落库；reject=驳回、丢弃该项' },
        ids: { type: 'array', items: { type: 'integer' }, description: '要批准/驳回的队列项 id（来自 list）' },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['ok', 'items'],
        properties: {
          ok: { type: 'boolean' },
          applied: { type: 'integer' },
          items: {
            type: 'array',
            items: {
              type: 'object',
              additionalProperties: true,
              properties: {
                id: { type: 'integer' },
                kind: { type: 'string' },
                level: { type: 'string' },
                target_id: { type: 'string' },
                title: { type: 'string' },
              },
            },
          },
        },
      },
      render: (_args, value) => {
        const v = value as { ok?: boolean; applied?: unknown; items?: Array<{ id: number; kind: string; level?: unknown; target_id: string; title?: string }> }
        if (typeof v.applied === 'number') return [{ type: 'text' as const, text: `已处理 ${v.applied} 项。` }]
        const items = v.items ?? []
        if (items.length === 0) return [{ type: 'text' as const, text: '待审队列是空的。' }]
        const lines = items.map((it) => `#${it.id} ${it.kind === 'merge' ? '合并' : it.kind === 'create' ? '新建规则' : '状态改'} ${String(it.level ?? '')} ${it.target_id}${it.title ? ` 「${it.title}」` : ''}${((it as { seen_count?: number }).seen_count ?? 0) >= 3 ? `（反复提案 ×${(it as { seen_count?: number }).seen_count}）` : ''}`)
        return [{ type: 'text' as const, text: `待审 ${items.length} 项：\n${lines.join('\n')}\n批准：memory_pending approve ids=[…]；驳回：reject ids=[…]（只清队列，库不变）。` }]
      },
    },
    async execute(args: unknown, exec: ToolRunContext) {
      const parsed = args as { action?: unknown; ids?: unknown }
      const action = typeof parsed.action === 'string' ? parsed.action : 'list'
      const ids = Array.isArray(parsed.ids) ? parsed.ids.map((n) => Number(n)).filter((n) => Number.isFinite(n)) : []
      const workspace = workspaceOf(exec)
      if (!workspace) throw new Error('memory_pending: 无法确定工作区（会话无 cwd）')
      const db = getDb(workspace, dir)
      if (action === 'list') {
        const expired = db.expirePending()
        const items = db.listPending('pending').map((r) => ({ id: r.id, kind: r.kind, level: r.level ?? '', target_id: r.target_id, title: titleOf(r.payload), seen_count: r.seen_count }))
        return { ok: true, items, expired }
      }
      refuseOrThrow('write', exec)
      let applied = 0
      for (const id of ids) {
        const row = db.listPending(null).find((r) => r.id === id)
        if (!row) continue
        if (action === 'reject') {
          if (db.setPendingStatus(id, 'rejected')) applied += 1
          continue
        }
        let payload: { patch?: Record<string, unknown>; into?: unknown } = {}
        try {
          payload = JSON.parse(row.payload ?? '{}') as typeof payload
        } catch {
          payload = {}
        }
        if (row.kind === 'update' && row.level !== null && payload.patch !== undefined) {
          if (db.update(row.level as never, row.target_id, payload.patch as never)) {
            db.setPendingStatus(id, 'approved')
            applied += 1
          }
        } else if (row.kind === 'create') {
          // 规则候选（2026-12-08 方案③）：dream 提出的 rules 候选只有批准后才落库，
          // 避免未经用户拍板就改变全局行为准则。
          const spec = (payload as { create?: Record<string, unknown> }).create
          const text = typeof spec?.content === 'string' ? spec.content.trim() : ''
          if (text !== '') {
            const project = typeof spec?.project === 'string' && spec.project !== '' ? spec.project : '全局'
            const levelRaw = typeof spec?.level === 'string' ? spec.level : 'rules'
            const level = levelRaw === 'rules' ? 'rules' : 'rules'
            db.insert({
              level,
              content: text,
              importance: Number.isInteger(spec?.importance) ? Number(spec?.importance) : 3,
              keywords: normalizeKeywords(spec?.keywords),
              project,
              title: typeof spec?.title === 'string' && spec.title !== '' ? spec.title : null,
              source_session: typeof spec?.source_session === 'string' ? spec.source_session : null,
              editHistory_infoFrom: `dream-create-${new Date().toISOString().slice(0, 10)}`,
            } as never)
            db.setPendingStatus(id, 'approved')
            applied += 1
          }
        } else if (row.kind === 'merge') {
          const src = db.findById(row.target_id)
          const dst = db.findById(String(payload.into ?? ''))
          if (src !== undefined && dst !== undefined && src.row.status === 'active' && dst.row.status === 'active') {
            const keywords = [...new Set([...(dst.row.keywords ?? []), ...(src.row.keywords ?? [])])].slice(0, 12)
            const survivorOk = db.update(dst.level, dst.row.id, { importance: Math.max(dst.row.importance, src.row.importance), keywords })
            const sourceOk = db.update(src.level, src.row.id, { status: 'archived' })
            if (survivorOk && sourceOk) {
              db.setPendingStatus(id, 'approved')
              applied += 1
            }
          } else {
            // 撤回/已被别处处理（任一端已非 active）：不写死条目、不归档源条，队列标 rejected 免得反复出现。
            db.setPendingStatus(id, 'rejected')
          }
        }
      }
      return { ok: true, items: [], applied }
    },
  }
}

function updateTool(dir: string, privacy: boolean, reco: RecallOptions = {}): ToolDefinition {
  // 归档前的语义孤条检查（#semantic）：语义关着时退回旧的 importance 规则。
  const semanticOn = (): boolean => reco.semanticRecall?.() === true
  return {
    name: 'memory_update',
    description: T('memory_update.description') + privacySuffix(privacy),
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['id'],
      properties: {
        id: { type: 'string', description: T('memory_update.param.id') },
        content: { type: 'string', description: T('memory_update.param.content') },
        status: { type: 'string', enum: ['active', 'archived', 'stale'], description: T('memory_update.param.status') },
        importance: { type: 'integer', description: T('memory_update.param.importance') },
        goal: { type: 'string', description: T('memory_update.param.goal') },
        project: { type: 'string', description: T('memory_update.param.project') },
        keywords: {
          anyOf: [
            { type: 'array', items: { type: 'string' } },
            { type: 'string' },
          ],
          description: T('memory_update.param.keywords'),
        },
        successor_id: { type: 'string', description: T('memory_update.param.successor_id') },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['ok'],
        properties: {
          ok: { type: 'boolean' },
          id: { type: 'string' },
          level: { type: 'string' },
          queued: { type: 'integer' },
        },
      },
      render: (_args, value) => {
        const v = value as { ok?: boolean; level?: unknown; id?: unknown; queued?: unknown }
        if (typeof v.queued === 'number') {
          return [{ type: 'text' as const, text: `⏳ 已入待审队列 #${v.queued}（${String(v.level ?? '')} ${String(v.id ?? '')}）：整理轮不直接改库，等用户用 memory_pending approve 才生效。` }]
        }
        return [{ type: 'text' as const, text: v.ok ? `✅ 已更新（${String(v.level ?? '')} ${String(v.id ?? '')}）。` : '更新失败：未找到该记忆。' }]
      },
    },
    async execute(args: unknown, exec: ToolRunContext) {
      refuseOrThrow('write', exec)
      const parsed = args as { id?: unknown; content?: unknown; status?: unknown; importance?: unknown; goal?: unknown; project?: unknown; keywords?: unknown; successor_id?: unknown }
      const id = typeof parsed.id === 'string' ? parsed.id.trim() : ''
      if (!id) throw new Error('memory_update: id 不能为空')
      const workspace = workspaceOf(exec)
      if (!workspace) throw new Error('memory_update: 无法确定工作区（会话无 cwd）——记忆工具需在有工作区 cwd 的会话内调用，外部/无会话调用链不受支持（#94）')
      const db = getDb(workspace, dir)
      const sessionId = sessionIdOf(exec)
      // 写路径必须歧义拒绝（#62）：findById 取首条 + 拿解析出的全 id 去 update，
      // 会绕过 db.update 内部的 LIKE 歧义守卫、静默改错条目。多命中 → 报错列候选。
      const matches = db.findByIdAll(id)
      if (matches.length > 1) {
        const list = matches
          .map((m) => `${m.level}:${m.row.id} ${m.row.title || m.row.content.slice(0, 40)}`)
          .join('；')
        throw new Error(`memory_update: 短 id "${id}" 命中 ${matches.length} 条（${list}），请改用完整 id`)
      }
      const found = matches[0]
      if (!found) return { ok: false, id, level: '' }
      const patch: MemoryPatch = {}
      if (typeof parsed.content === 'string' && parsed.content.trim()) patch.content = parsed.content.trim()
      if (typeof parsed.status === 'string' && ['active', 'archived', 'stale'].includes(parsed.status)) patch.status = parsed.status as MemoryPatch['status']
      const importanceRaw = coerceNumber(parsed.importance)
      if (importanceRaw !== undefined) patch.importance = Math.round(importanceRaw)
      if (typeof parsed.goal === 'string' && parsed.goal.trim() && found.level === 'topic') patch.goal = parsed.goal.trim()
      if (typeof parsed.project === 'string' && (found.level === 'project' || found.level === 'fact' || found.level === 'lesson' || found.level === 'rules' || found.level === 'topic')) {
        const cleared = parsed.project.trim() === ''
        patch.project = cleared ? null : parsed.project.trim()
        // 锚定当前 project（命中检索限定"全局+当前项目"）；"全局"、清空归属、多项目（逗号分隔）不锚定。
        if (!cleared && !isGlobalProject(String(patch.project)) && !String(patch.project).includes(',')) setCurrentProject(workspace, sessionId ?? 'unknown', patch.project, dir)
      }
      {
        // 空数组 / 未提供 = 不更新（用户拍板：防 AI 幻觉"不想改关键词"却传 [] 把关键词全清空）；
        // 字符串形态经通道兜底归一后同样接受（issue #24）。
        const kw = normalizeKeywords(parsed.keywords)
        if (kw.length > 0) patch.keywords = kw
      }
      // editHistory（建议三）：patch 非空才追加事件；动作=status 变更（archive/stale）
      // 或字段 patch（update），由 patch 内容判定；空 patch（"不更新"语义）无事件。
      // 归档护栏（用户 2026-12-06：「我好不容易攒的记忆你找不回来那不浪费了吗」）：
      // 归档 = 立刻从检索与注入里消失，而整理轮只处理 active → 永不自动复活。重要条目
      // 归档必须指名接班人，否则宁可留着。判据用改后的 importance（本次一并调低就按低的算）。
      let hasSuccessor = false
      if (patch.status === 'archived') {
        const effectiveImportance = patch.importance ?? found.row.importance
        if (effectiveImportance >= ARCHIVE_GUARD_IMPORTANCE) {
          const successorRaw = typeof parsed.successor_id === 'string' ? parsed.successor_id.trim() : ''
          if (!successorRaw) {
            throw new Error(`memory_update: 重要条目（importance=${effectiveImportance}）归档必须给 successor_id——指向取代它的那条新记忆；没有接班人就不要归档，改内容让它继续可用`)
          }
          const successors = db.findByIdAll(successorRaw)
          if (successors.length > 1) {
            const list = successors.map((m) => `${m.level}:${m.row.id}`).join('；')
            throw new Error(`memory_update: successor_id "${successorRaw}" 命中 ${successors.length} 条（${list}），请改用完整 id`)
          }
          const successor = successors[0]
          if (!successor) throw new Error(`memory_update: successor_id "${successorRaw}" 不存在——接班人必须是库里真实存在的一条记忆`)
          if (successor.row.id === found.row.id) throw new Error('memory_update: successor_id 不能指向自己')
          if (successor.row.status !== 'active') {
            throw new Error(`memory_update: successor_id "${successor.row.id}" 当前状态是 ${successor.row.status}，接班人必须是 active`)
          }
          hasSuccessor = true
        }
      }
      // 语义孤条护栏（#semantic，用户 2026-12-06「原则就是别浪费我的记忆」）：
      // importance 是写记忆时自己打的分数，靠不住——实测 958 条被标 imp≤2 的条目里
      // 96% 仍是「还能用、只是这轮没轮到」，302 条干脆是硬规则。真正决定风险的
      // 不是分数，是有没有邻居：库里孑然一身的独条一旦归档就再也想不起来，
      // 有邻居的至少还有同主题条目能把它勾回来。所以低分条目无接班人时，
      // 再看语义最近邻；连一个邻居都没有的一律不许归档。
      if (patch.status === 'archived' && !hasSuccessor && semanticOn()) {
        const semIndex = reco.semanticIndex?.(workspace)
        if (semIndex !== undefined) {
          try {
            const rows = LEVELS.flatMap((lv) => db.list(lv, { status: 'active' })).filter((r) => r.id !== found.row.id)
            const docs = rows.map((r) => ({ id: r.id, title: r.title, content: r.content, keywords: r.keywords }))
            await semIndex.ensureIndexed(docs)
            const vector = await semIndex.embedRaw(semanticTextOf({ title: found.row.title, content: found.row.content, keywords: found.row.keywords }))
            if (vector !== undefined && docs.length > 0) {
              const ranked = semIndex.search(vector, docs.map((d) => d.id), 1)
              const best = ranked.length > 0 ? ranked[0].score : 0
              if (best < LONELY_NEIGHBOR_SCORE) {
                throw new Error(`memory_update: 这条（importance=${patch.importance ?? found.row.importance}）在库里没有同主题邻居（最接近的一条余弦 ${best.toFixed(3)} < ${LONELY_NEIGHBOR_SCORE}），归档后就再也想不起来了。要归档请给 successor_id；否则留着它，或者用 memory_update 把内容改准确。`)
              }
            }
          } catch (error) {
            if (error instanceof Error && error.message.startsWith('memory_update: 这条')) throw error
            console.error('[meow-memory] 归档前的语义邻居检查失败，按旧规则处理：', error instanceof Error ? error.message : String(error))
          }
        }
      }
      const editCtx = editContextOf(exec, workspace, dir)
      if (editCtx && Object.keys(patch).length > 0) {
        const action = patch.status === 'archived' ? 'archive' : patch.status === 'stale' ? 'stale' : 'update'
        patch.editHistory = appendEditEvent(found.row.editHistory_infoFrom, editEventOf(editCtx, action))
      }
      // 待审队列：整理轮不直接吞记忆。dream 一轮能扫几十上百条，归档/完结一旦落库就
      // 从检索与注入里消失（dream 只取 active，永不自动复活），用户事后无从察觉。
      // 所以 dream 场景下的这类动作先入队，等 memory_pending approve 再执行。
      if (editCtx?.scenario === 'dream' && dreamPendingGate() && (patch.status === 'archived' || patch.status === 'stale')) {
        const queued = db.insertPending({
          kind: 'update',
          level: found.level,
          targetId: found.row.id,
          payload: { patch, title: found.row.title, preview: found.row.content.slice(0, 120) },
          sessionId,
        })
        return { ok: true, id: found.row.id, level: found.level, queued }
      }
      // 记忆时间戳 = 最后更新时间：db.update 内部自动刷新 updated_at（任何 update 都刷新）。
      // patch 为空（如只想传 keywords:[] 表达"不更新"）→ 视为调用成功、无字段变化。
      const ok = Object.keys(patch).length > 0 ? db.update(found.level, found.row.id, patch) : true
      // 写痕迹（v0.23.0）：实际落库（patch 非空且 update 成功）才记——空 patch 无字段变化不算写。
      if (ok && Object.keys(patch).length > 0) markWritten(workspace, sessionId ?? 'unknown', [found.row.id], dir)
      // 写后即编码（#semantic）：改了正文或关键词 = 向量文本变了，当场重算，
      // 否则语义路还拿旧文本比对（同义说法搜不到刚改过的这条）。只改 importance/
      // status 这类不进向量的字段时不重算，省一次子进程往返。
      const vectorTextChanged = patch.content !== undefined || patch.keywords !== undefined
      if (ok && vectorTextChanged && semanticOn()) {
        const after = db.findById(found.row.id)?.row
        if (after !== undefined && after.status === 'active') await persistVector(reco.semanticIndex?.(workspace), after)
      }
      // ③ 归档回执（2026-12-06）：归档是不可逆的静默操作，攒一条计数，下一条含真实用户
      // 消息的注入里报「本次归档 N 条（其中重要 M 条）」——用户才知道被收走了多少。
      if (ok && patch.status === 'archived' && sessionId !== null) {
        const prev = readArchiveReceipt(workspace, sessionId, dir)
        const effectiveImportance = patch.importance ?? found.row.importance
        setArchiveReceipt(workspace, sessionId, {
          archived: (prev?.archived ?? 0) + 1,
          important: (prev?.important ?? 0) + (effectiveImportance >= ARCHIVE_GUARD_IMPORTANCE ? 1 : 0),
          at: Date.now(),
        }, dir)
      }
      return { ok, id: found.row.id, level: found.level }
    },
    presentCall(args: unknown): { card: 'generic'; title: string; kind: 'write' } {
      const parsed = args as { id?: unknown; status?: unknown }
      return { card: 'generic', title: `memory_update: ${String(parsed.id ?? '').slice(0, 12)}${parsed.status ? ` → ${String(parsed.status)}` : ''}`, kind: 'write' }
    },
  }
}

/**
 * memory_project：取回某项目的完整注入段落（用户拍板规格）。
 * - 非 todo 子标签：active 条目全部；
 * - todo 子标签：active 全部为「To do list：」+ stale（已完成）按 updated_at 取最近 5 条为「已完成：」；
 * - 组内按记忆时间戳旧→新；只拼 content 纯文本，不写复杂格式。
 * 段落构造与压缩重注入共用 buildProjectSectionText（v0.21.0，inject.ts）。
 */
function projectTool(dir: string): ToolDefinition {
  return {
    name: 'memory_project',
    description: T('memory_project.description'),
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['project'],
      properties: {
        project: { type: 'string', description: T('memory_project.param.project') },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['project', 'text'],
        properties: {
          project: { type: 'string' },
          text: { type: 'string', description: T('memory_project.out.text') },
        },
      },
      render: (_args, value) => {
        const v = value as { text?: unknown }
        return [{ type: 'text' as const, text: String(v.text ?? '') }]
      },
    },
    async execute(args: unknown, exec: ToolRunContext) {
      refuseOrThrow('read', exec)
      const parsed = args as { project?: unknown }
      const project = typeof parsed.project === 'string' ? parsed.project.trim() : ''
      if (!project) throw new Error('memory_project: project 不能为空')
      const workspace = workspaceOf(exec)
      if (!workspace) throw new Error('memory_project: 无法确定工作区（会话无 cwd）——记忆工具需在有工作区 cwd 的会话内调用，外部/无会话调用链不受支持（#94）')
      const db = getDb(workspace, dir)
      // 锚定当前 project：用户话题切到某项目时 AI 调 memory_project → 命中检索立即跟进；"全局"与多项目不锚定。
      const sessionId = sessionIdOf(exec)
      if (!isGlobalProject(project) && !project.includes(',')) setCurrentProject(workspace, sessionId ?? 'unknown', project, dir)
      // 查阅留痕（v0.21.0）：本会话查阅过的项目记入 sessions/<id>.json——会话压缩成功后
      // 按此清单重注入项目全景。全局标记不记（markProjectQueried 内部过滤，全局层走快照）；
      // 多项目参数按逗号拆开逐个记（重注入按单项目段落拼装）。
      markProjectQueried(workspace, sessionId ?? 'unknown', project, dir)
      const text = buildProjectSectionText(db, workspace, project, dir)
      if (text === null) {
        return { project, text: L('project.empty', { name: project }) }
      }
      return { project, text }
    },
    presentCall(args: unknown): { card: 'generic'; title: string; kind: 'read' } {
      const parsed = args as { project?: unknown }
      return { card: 'generic', title: `memory_project: ${String(parsed.project ?? '').slice(0, 24)}`, kind: 'read' }
    },
  }
}

/**
 * memory_audit（用户拍板 2026-12-06）：只读「记忆体检」。
 * 输出三组线索，供用户圈定后再动手：
 * - duplicates：跨层近似重复对（同文既记 fact 又记 lesson / project 之类）；
 * - cold：从未命中 + 够老 + importance≤2 的冷条目（是最可能的「占位记忆」）；
 * - archived：已归档条目（归档≠删除，可用 memory_restore 复活）。
 * 铁律：本工具绝不写库。测试用「前后逐行序列化必须逐字节一致」守住这条。
 * 归档条目单列、不进 cold——否则用户会把「已经收起来的东西」再归档一次。
 */
function auditTool(dir: string, reco: RecallOptions = {}): ToolDefinition {
  const semanticOn = (): boolean => reco.semanticRecall?.() === true
  return {
    name: 'memory_audit',
    description: T('memory_audit.description'),
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        min_age_days: { type: 'integer', description: T('memory_audit.param.min_age_days') },
        max_importance: { type: 'integer', description: T('memory_audit.param.max_importance') },
        limit: { type: 'integer', description: T('memory_audit.param.limit') },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['note', 'counts', 'duplicates', 'cold', 'archived'],
        properties: {
          note: { type: 'string', description: T('memory_audit.out.note') },
          counts: {
            type: 'object',
            additionalProperties: false,
            required: ['duplicates', 'cold', 'archived'],
            properties: {
              duplicates: { type: 'integer' },
              cold: { type: 'integer' },
              archived: { type: 'integer' },
            },
          },
          duplicates: {
            type: 'array',
            items: {
              type: 'object',
              additionalProperties: false,
              required: ['idA', 'levelA', 'idB', 'levelB', 'similarity', 'preview'],
              properties: {
                idA: { type: 'string' },
                levelA: { type: 'string' },
                idB: { type: 'string' },
                levelB: { type: 'string' },
                similarity: { type: 'number' },
                preview: { type: 'string' },
              },
            },
          },
          cold: {
            type: 'array',
            items: {
              type: 'object',
              additionalProperties: false,
              required: ['id', 'level', 'importance', 'title', 'updated_at', 'preview'],
              properties: {
                id: { type: 'string' },
                level: { type: 'string' },
                importance: { type: 'integer' },
                title: { type: 'string' },
                updated_at: { type: 'string' },
                preview: { type: 'string' },
              },
            },
          },
          archived: {
            type: 'array',
            items: {
              type: 'object',
              additionalProperties: false,
              required: ['id', 'level', 'title', 'updated_at', 'preview'],
              properties: {
                id: { type: 'string' },
                level: { type: 'string' },
                title: { type: 'string' },
                updated_at: { type: 'string' },
                preview: { type: 'string' },
              },
            },
          },
        },
      },
      render: (_args, value) => {
        const v = value as {
          note?: string
          duplicates?: Array<{ idA: string; levelA: string; idB: string; levelB: string; similarity: number; preview: string }>
          cold?: Array<{ id: string; level: string; importance: number; updated_at: string; preview: string }>
          archived?: Array<{ id: string; level: string; updated_at: string; preview: string }>
        }
        const lines: string[] = [String(v.note ?? '')]
        if ((v.duplicates ?? []).length > 0) {
          lines.push('', `重复线索 ${(v.duplicates ?? []).length} 组：`)
          for (const d of v.duplicates ?? []) {
            lines.push(`  ${d.levelA}:${d.idA}  ≈  ${d.levelB}:${d.idB}  相似度=${(Math.round(d.similarity * 100) / 100)}  ${d.preview}`)
          }
        }
        if ((v.cold ?? []).length > 0) {
          lines.push('', `冷条目 ${(v.cold ?? []).length} 条（从未命中、够老、importance 低）：`)
          for (const c of v.cold ?? []) lines.push(`  ${c.level}:${c.id}  importance=${c.importance}  更新于 ${c.updated_at}  ${c.preview}`)
        }
        if ((v.archived ?? []).length > 0) {
          lines.push('', `已归档 ${(v.archived ?? []).length} 条（归档不是删除，memory_restore 可复活）：`)
          for (const a of v.archived ?? []) lines.push(`  ${a.level}:${a.id}  归档于 ${a.updated_at}  ${a.preview}`)
        }
        lines.push('', '本报告只读，未改动任何记忆。要复活某条：memory_restore(id)；要作废某条：memory_update(status="archived")。')
        return [{ type: 'text' as const, text: lines.join('\n') }]
      },
    },
    async execute(args: unknown, exec: ToolRunContext) {
      refuseOrThrow('read', exec)
      const parsed = args as { min_age_days?: unknown; max_importance?: unknown; limit?: unknown }
      const minAgeDays = Math.max(0, Math.round(coerceNumber(parsed.min_age_days) ?? 90))
      const maxImportance = Math.min(4, Math.max(1, Math.round(coerceNumber(parsed.max_importance) ?? 2)))
      const limit = Math.min(100, Math.max(1, Math.round(coerceNumber(parsed.limit) ?? 20)))
      const workspace = workspaceOf(exec)
      if (!workspace) throw new Error('memory_audit: 无法确定工作区（会话无 cwd）——记忆工具需在有工作区 cwd 的会话内调用，外部/无会话调用链不受支持（#94）')
      const db = getDb(workspace, dir)
      const now = Date.now()
      const head = (s: string): string => (s.length > 60 ? `${s.slice(0, 60)}…` : s)

      // ── 归档条目（单列，不进 cold）──
      const archived: Array<{ id: string; level: string; title: string; updated_at: string; preview: string }> = []
      for (const level of LEVELS) {
        for (const row of db.list(level, { status: 'archived' })) {
          if (archived.length >= limit) break
          archived.push({ id: row.id, level, title: row.title ?? '', updated_at: relativeTime(row.updated_at), preview: head(row.content) })
        }
      }

      // ── 冷条目：从未命中（hit_count=0）+ 够老（updated_at 距今 ≥ minAgeDays）+ importance ≤ maxImportance ──
      const coldCutoff = now - minAgeDays * 86_400_000
      const coldRows: Array<{ level: Level; row: MemoryRow }> = []
      for (const level of LEVELS) {
        for (const row of db.list(level, { status: 'active' })) {
          if (row.hit_count !== 0) continue
          if (row.importance > maxImportance) continue
          if (row.updated_at > coldCutoff) continue
          coldRows.push({ level, row })
        }
      }
      const cold = coldRows
        .sort((a, b) => a.row.updated_at - b.row.updated_at)
        .slice(0, limit)
        .map(({ level, row }) => ({
          id: row.id,
          level,
          importance: row.importance,
          title: row.title ?? '',
          updated_at: relativeTime(row.updated_at),
          preview: head(row.content),
        }))

      // ── 跨层重复：倒排分桶（跳过高频词，避免 O(n²) 全比），再逐对算 bigram Jaccard ──
      const candidates: Array<{ id: string; level: Level; content: string }> = []
      const rowOfKey = new Map<string, MemoryRow>()
      for (const level of LEVELS) {
        for (const row of db.list(level, { status: 'active' })) {
          if (row.content.trim().length < 8) continue
          candidates.push({ id: row.id, level, content: row.content })
          rowOfKey.set(`${level}:${row.id}`, row)
        }
      }
      const df = new Map<string, number>()
      const toksOf = new Map<string, string[]>()
      for (const c of candidates) {
        const toks = [...new Set(tokenize(c.content))]
        toksOf.set(`${c.level}:${c.id}`, toks)
        for (const t of toks) df.set(t, (df.get(t) ?? 0) + 1)
      }
      const stop = new Set<string>()
      const dfCap = Math.max(20, Math.floor(candidates.length * 0.05))
      for (const [t, n] of df) if (n > dfCap) stop.add(t)
      const buckets = new Map<string, string[]>()
      for (const c of candidates) {
        for (const t of toksOf.get(`${c.level}:${c.id}`) ?? []) {
          if (stop.has(t)) continue
          const list = buckets.get(t)
          if (list === undefined) buckets.set(t, [`${c.level}:${c.id}`])
          else list.push(`${c.level}:${c.id}`)
        }
      }
      const byKey = new Map(candidates.map((c) => [`${c.level}:${c.id}`, c]))
      const pairs = new Map<string, { a: typeof candidates[number]; b: typeof candidates[number]; score: number }>()
      let budget = 200_000
      for (const members of buckets.values()) {
        if (members.length < 2) continue
        for (let i = 0; i < members.length && budget > 0; i++) {
          for (let j = i + 1; j < members.length && budget > 0; j++) {
            budget--
            const a = byKey.get(members[i])
            const b = byKey.get(members[j])
            if (a === undefined || b === undefined) continue
            const key = a.id < b.id ? `${a.level}:${a.id}|${b.level}:${b.id}` : `${b.level}:${b.id}|${a.level}:${a.id}`
            if (pairs.has(key)) continue
            if (a.content === b.content) {
              pairs.set(key, { a, b, score: 1 })
              continue
            }
            const score = similarity(a.content, b.content)
            if (score >= DEDUP_THRESHOLD) pairs.set(key, { a, b, score })
          }
        }
      }
      // 语义重复对（#semantic）：字面查不出的「换个说法说同一件事」。
      // 只比同层（跨层的语义近邻多数是「同主题的另一件事」，不能当重复），
      // 门槛取 SEMANTIC_DEDUP_SCORE（全库 active 内部最近邻中位 0.81、≥0.95 仅 0.2%）。
      // 只读：不写回执、不改任何行。
      let semanticPairs = 0
      if (semanticOn()) {
        const semIndex = reco.semanticIndex?.(workspace)
        if (semIndex !== undefined) {
          try {
            const docs = candidates.map((c) => {
              const row = rowOfKey.get(`${c.level}:${c.id}`)
              return { id: c.id, level: c.level, title: row?.title ?? null, content: c.content, keywords: row?.keywords ?? [] }
            })
            await semIndex.ensureIndexed(docs.map((d) => ({ id: d.id, title: d.title, content: d.content, keywords: d.keywords })))
            const byLevel = new Map<string, typeof docs>()
            for (const d of docs) {
              const list = byLevel.get(d.level)
              if (list === undefined) byLevel.set(d.level, [d])
              else list.push(d)
            }
            for (const list of byLevel.values()) {
              for (let i = 0; i < list.length; i++) {
                const left = list[i]
                const lv = semIndex.vectorOf(left.id)
                if (lv === undefined) continue
                for (let j = i + 1; j < list.length; j++) {
                  const right = list[j]
                  const rv = semIndex.vectorOf(right.id)
                  if (rv === undefined) continue
                  const score = cosineSimilarity(lv, rv)
                  if (score < SEMANTIC_DEDUP_SCORE) continue
                  const key = left.id < right.id ? `${left.level}:${left.id}|${right.level}:${right.id}` : `${right.level}:${right.id}|${left.level}:${left.id}`
                  if (pairs.has(key)) continue
                  pairs.set(key, {
                    a: { id: left.id, level: left.level as Level, content: left.content },
                    b: { id: right.id, level: right.level as Level, content: right.content },
                    score,
                  })
                  semanticPairs += 1
                }
              }
            }
          } catch (error) {
            console.error('[meow-memory] memory_audit 语义比对失败，本报告仅含字面重复：', error instanceof Error ? error.message : String(error))
          }
        }
      }
      const duplicates = [...pairs.values()]
        .sort((x, y) => y.score - x.score)
        .slice(0, limit)
        .map(({ a, b, score }) => ({
          idA: a.id,
          levelA: a.level,
          idB: b.id,
          levelB: b.level,
          similarity: Math.round(score * 1000) / 1000,
          preview: head(a.content),
        }))

      const note = [
        `记忆体检（只读）：活库 ${db.activeSearchableCount()} 条可检索条目；`,
        `冷条目阈值=从未命中 + 更新距今≥${minAgeDays} 天 + importance≤${maxImportance}；`,
        `重复判定=字面 bigram≥${DEDUP_THRESHOLD}${semanticOn() ? `，或同层语义余弦≥${SEMANTIC_DEDUP_SCORE}（本次语义补到 ${semanticPairs} 对）` : ''}；`,
        `单组最多列 ${limit} 条。`,
      ].join('')
      return { note, counts: { duplicates: duplicates.length, cold: cold.length, archived: archived.length }, duplicates, cold, archived }
    },
    presentCall(): { card: 'generic'; title: string; kind: 'read' } {
      return { card: 'generic', title: 'memory_audit: 记忆体检（只读）', kind: 'read' }
    },
  }
}

/**
 * memory_merge（用户 2026-12-06 拍板，可自动执行）：「同级的，或者不同级但是也同义的
 * 也可以合并」「原则就是别浪费我的记忆，但是多余的也不用留着」。
 *
 * 语义：把 id 这条并进 into 这条——幸存者合并关键词 ∪、importance 取最大、编辑史留痕，
 * 被并的那条转 archived 并把 into 记作 successor_id（正好满足归档护栏，不留悬空）。
 * 不合并正文：正文是两条各自的事实，硬拼成一段会变成谁都看不懂的缝合怪；关键词与
 * 打分合了，检索侧就已经是一条了。要改正文请用 memory_update。
 *
 * 跨层必须过双高门槛（语义 ≥0.92 且字面 ≥0.40）；语义关着时只允许同层。
 */
function mergeTool(dir: string, reco: RecallOptions = {}): ToolDefinition {
  const semanticOn = (): boolean => reco.semanticRecall?.() === true
  return {
    name: 'memory_merge',
    description: T('memory_merge.description'),
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['id', 'into'],
      properties: {
        id: { type: 'string', description: T('memory_merge.param.id') },
        into: { type: 'string', description: T('memory_merge.param.into') },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['ok', 'survivor', 'merged', 'level', 'merged_count'],
        properties: {
          ok: { type: 'boolean' },
          survivor: { type: 'string' },
          merged: { type: 'string' },
          level: { type: 'string' },
          merged_count: { type: 'integer' },
          queued: { type: 'integer' },
        },
      },
      render: (_args, value) => {
        const v = value as { ok?: boolean; survivor?: string; merged?: string; level?: string; queued?: unknown }
        if (v.ok !== true) return [{ type: 'text' as const, text: '合并失败：两条记忆没找到。' }]
        if (typeof v.queued === 'number') {
          return [{ type: 'text' as const, text: `⏳ 已入待审队列 #${v.queued}：${String(v.merged ?? '')} → ${String(v.survivor ?? '')}，等用户 approve 才真正合并。` }]
        }
        return [{ type: 'text' as const, text: `已合并：${String(v.level ?? '')} ${String(v.merged ?? '')} → 并进 ${String(v.survivor ?? '')}（被并的那条转为 archived，successor 指向幸存者）。` }]
      },
    },
    async execute(args: unknown, exec: ToolRunContext) {
      refuseOrThrow('write', exec)
      const parsed = args as { id?: unknown; into?: unknown }
      const sourceId = typeof parsed.id === 'string' ? parsed.id.trim() : ''
      const intoId = typeof parsed.into === 'string' ? parsed.into.trim() : ''
      if (!sourceId || !intoId) throw new Error('memory_merge: id 与 into 都不能为空')
      const workspace = workspaceOf(exec)
      if (!workspace) throw new Error('memory_merge: 无法确定工作区（会话无 cwd）——记忆工具需在有工作区 cwd 的会话内调用（#94）')
      const db = getDb(workspace, dir)
      const resolveOne = (raw: string, field: string) => {
        const matches = db.findByIdAll(raw)
        if (matches.length > 1) {
          const list = matches.map((m) => `${m.level}:${m.row.id}`).join('；')
          throw new Error(`memory_merge: ${field} "${raw}" 命中 ${matches.length} 条（${list}），请改用完整 id`)
        }
        const found = matches[0]
        if (!found) throw new Error(`memory_merge: ${field} "${raw}" 不存在`)
        return found
      }
      const source = resolveOne(sourceId, 'id')
      const survivor = resolveOne(intoId, 'into')
      if (source.row.id === survivor.row.id) throw new Error('memory_merge: 不能把自己并进自己')
      if (survivor.row.status !== 'active') throw new Error(`memory_merge: into "${survivor.row.id}" 当前状态是 ${survivor.row.status}，幸存者必须是 active`)
      const sameLevel = source.level === survivor.level
      if (!sameLevel) {
        // 跨层：语义关着就没法判同义，直接拒绝（宁可用户手动用 memory_update）。
        if (!semanticOn()) throw new Error('memory_merge: 跨层合并需要语义召回开着（要判「不同级但是同义」）；同层合并不受此限')
        const literal = similarity(source.row.content, survivor.row.content)
        if (literal < CROSS_LEVEL_MERGE_LITERAL) {
          throw new Error(`memory_merge: 跨层合并字面相似度只有 ${literal.toFixed(2)}（要求 ≥${CROSS_LEVEL_MERGE_LITERAL}），看着不像同一件事，不合并`)
        }
        const semIndex = reco.semanticIndex?.(workspace)
        if (semIndex === undefined) throw new Error('memory_merge: 语义索引未就绪，跨层合并暂时做不了')
        const docs = [
          { id: source.row.id, title: source.row.title, content: source.row.content, keywords: source.row.keywords },
          { id: survivor.row.id, title: survivor.row.title, content: survivor.row.content, keywords: survivor.row.keywords },
        ]
        await semIndex.ensureIndexed(docs)
        const [sv, vv] = [semIndex.vectorOf(source.row.id), semIndex.vectorOf(survivor.row.id)]
        if (sv === undefined || vv === undefined) throw new Error('memory_merge: 两条里有一条还没编码，跨层合并暂时做不了')
        const cosine = cosineSimilarity(sv, vv)
        if (cosine < CROSS_LEVEL_MERGE_SCORE) {
          throw new Error(`memory_merge: 跨层合并语义余弦只有 ${cosine.toFixed(3)}（要求 ≥${CROSS_LEVEL_MERGE_SCORE}），不是同一件事，不合并`)
        }
      }
      const editCtx = editContextOf(exec, workspace, dir)
      // 待审队列：dream 的合并 = 一条转 archived + 一条被改写，同样是不可逆的静默变更，先入队。
      if (editCtx?.scenario === 'dream' && dreamPendingGate()) {
        const queued = db.insertPending({
          kind: 'merge',
          level: source.row.level,
          targetId: source.row.id,
          payload: {
            id: source.row.id,
            into: survivor.row.id,
            sourceLevel: source.level,
            survivorLevel: survivor.level,
            title: source.row.title,
            preview: source.row.content.slice(0, 120),
          },
          sessionId: sessionIdOf(exec),
        })
        return { ok: true, survivor: survivor.row.id, merged: source.row.id, level: source.level, merged_count: 0, queued }
      }
      // 幸存者：关键词并集、importance 取大；正文不动。
      const mergedKeywords = [...new Set([...(survivor.row.keywords ?? []), ...(source.row.keywords ?? [])].map((k) => k.trim()).filter((k) => k.length > 0))].slice(0, 12)
      const survivorPatch: MemoryPatch = {
        importance: Math.max(survivor.row.importance, source.row.importance),
        keywords: mergedKeywords,
      }
      if (editCtx) survivorPatch.editHistory = appendEditEvent(survivor.row.editHistory_infoFrom, editEventOf(editCtx, 'merge'))
      const survivorOk = db.update(survivor.level, survivor.row.id, survivorPatch)
      const sourcePatch: MemoryPatch = { status: 'archived' }
      if (editCtx) sourcePatch.editHistory = appendEditEvent(source.row.editHistory_infoFrom, editEventOf(editCtx, 'merge'))
      const sourceOk = db.update(source.level, source.row.id, sourcePatch)
      const sessionId = sessionIdOf(exec)
      if (survivorOk) markWritten(workspace, sessionId ?? 'unknown', [survivor.row.id], dir)
      // 写后即编码：合并改了幸存者的关键词（向量文本含关键词），当场重算。
      if (survivorOk && semanticOn()) {
        const after = db.findById(survivor.row.id)?.row
        if (after !== undefined) await persistVector(reco.semanticIndex?.(workspace), after)
      }
      // 合并进归档也算一次归档，回执里如实计数（不额外播报「重要」——这本来就是有接班人的）。
      if (sourceOk && sessionId !== null) {
        const prev = readArchiveReceipt(workspace, sessionId)
        setArchiveReceipt(workspace, sessionId, {
          archived: (prev?.archived ?? 0) + 1,
          important: prev?.important ?? 0,
          at: Date.now(),
        })
      }
      return {
        ok: survivorOk && sourceOk,
        survivor: survivor.row.id,
        merged: source.row.id,
        level: survivor.level,
        merged_count: mergedKeywords.length,
      }
    },
    presentCall(args: unknown): { card: 'generic'; title: string; kind: 'write' } {
      const parsed = args as { id?: unknown; into?: unknown }
      return { card: 'generic', title: `memory_merge: ${String(parsed.id ?? '').slice(0, 12)} → ${String(parsed.into ?? '').slice(0, 12)}`, kind: 'write' }
    },
  }
}

/**
 * memory_restore（用户拍板 2026-12-06）：把归档/过时条目复活成 active。
 * 存在的理由：归档 = 从检索里消失且永不自动复活（dream 只取 active），
 * 误归档等于永久失忆；本工具给一条可逆路径。
 * 写路径必须 findByIdAll 歧义拒绝（#62/#123），绝不猜。
 */
function restoreTool(dir: string): ToolDefinition {
  return {
    name: 'memory_restore',
    description: T('memory_restore.description'),
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['id'],
      properties: {
        id: { type: 'string', description: T('memory_restore.param.id') },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['ok', 'id', 'level', 'previous_status', 'changed'],
        properties: {
          ok: { type: 'boolean' },
          id: { type: 'string' },
          level: { type: 'string' },
          previous_status: { type: 'string' },
          changed: { type: 'boolean' },
        },
      },
      render: (_args, value) => {
        const v = value as { ok?: boolean; id?: string; level?: string; previous_status?: string; changed?: boolean }
        if (v.ok !== true) return [{ type: 'text' as const, text: `未复活：找不到记忆 ${String(v.id ?? '')}。` }]
        if (v.changed !== true) return [{ type: 'text' as const, text: `本条已是 active（${String(v.level ?? '')} ${String(v.id ?? '')}），无需复活。` }]
        return [{ type: 'text' as const, text: `已复活（${String(v.level ?? '')} ${String(v.id ?? '')}）：${String(v.previous_status ?? '')} → active，重新参与检索与注入。` }]
      },
    },
    async execute(args: unknown, exec: ToolRunContext) {
      refuseOrThrow('write', exec)
      const parsed = args as { id?: unknown }
      const id = typeof parsed.id === 'string' ? parsed.id.trim() : ''
      if (!id) throw new Error('memory_restore: id 不能为空')
      const workspace = workspaceOf(exec)
      if (!workspace) throw new Error('memory_restore: 无法确定工作区（会话无 cwd）——记忆工具需在有工作区 cwd 的会话内调用，外部/无会话调用链不受支持（#94）')
      const db = getDb(workspace, dir)
      const matches = db.findByIdAll(id)
      if (matches.length > 1) {
        const list = matches.map((m) => `${m.level}:${m.row.id} ${m.row.title || m.row.content.slice(0, 40)}`).join('；')
        throw new Error(`memory_restore: 短 id "${id}" 命中 ${matches.length} 条（${list}），请改用完整 id`)
      }
      const found = matches[0]
      if (!found) return { ok: false, id, level: '', previous_status: '', changed: false }
      const previous = found.row.status
      if (previous === 'active') return { ok: true, id: found.row.id, level: found.level, previous_status: previous, changed: false }
      const patch: MemoryPatch = { status: 'active' }
      const editCtx = editContextOf(exec, workspace, dir)
      if (editCtx) patch.editHistory = appendEditEvent(found.row.editHistory_infoFrom, editEventOf(editCtx, 'restore'))
      const ok = db.update(found.level, found.row.id, patch)
      if (ok) markWritten(workspace, sessionIdOf(exec) ?? 'unknown', [found.row.id], dir)
      return { ok, id: found.row.id, level: found.level, previous_status: previous, changed: ok }
    },
    presentCall(args: unknown): { card: 'generic'; title: string; kind: 'write' } {
      const parsed = args as { id?: unknown }
      return { card: 'generic', title: `memory_restore: ${String(parsed.id ?? '').slice(0, 12)}`, kind: 'write' }
    },
  }
}

/** 全局数据目录查看/切换（用户拍板 2026-09-25）：对用户=说一句话即可换目录，
 *  零代码零重启——不依赖 dsh 0.1.7 设置页写入链（其真机写入被拒、拒因静默）。
 *  切换=插件内部 switchHomeDir（同盘移动/跨盘复制+旧目录绝不自动删+失败留原地）。 */
function homeTool(): ToolDefinition {
  return {
    name: 'memory_home',
    description: T('memory_home.description'),
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        target: { type: 'string', description: T('memory_home.param.target') },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['note'],
        properties: { note: { type: 'string', description: T('memory_home.out.note') } },
      },
      render: (_args, value) => {
        const v = value as { note?: string }
        return [{ type: 'text' as const, text: String(v.note ?? '') }]
      },
    },
    async execute(args: unknown) {
      const parsed = args as { target?: unknown }
      const presets = homeDirPresets()
      const raw = typeof parsed.target === 'string' ? parsed.target.trim() : ''
      if (raw === '') {
        return { note: [
          `当前全局数据目录：${activeHomeDir()}`,
          `预设 default（系统用户主目录）：${presets.default}`,
          `预设 dsh-storage（DSH 根目录 Storage）：${presets['dsh-storage']}`,
          `预设 plugin-root（插件本体根目录）：${presets['plugin-root']}`,
          `不修改则不传 target；要切换请传预设标记或绝对路径。`,
        ].join('\n') }
      }
      const LEGAL = ['default', 'dsh-storage', 'plugin-root']
      const target = resolveHomeDir(raw)
      // 非法输入防误切：resolveHomeDir 会把非法值回落默认——这里识别出来直接报错
      const downgraded = target === resolveHomeDir(undefined) && !LEGAL.includes(raw)
      if (downgraded) {
        return { note: `无法识别的 target："${raw}"（可用预设标记或绝对路径）。当前目录未变：${activeHomeDir()}` }
      }
      const sw = switchHomeDir(target)
      if (sw.mode === 'same') return { note: `全局数据目录本就是 ${sw.to}，未变更。` }
      if (sw.mode === 'failed') return { note: `切换失败：${sw.error}。仍使用 ${sw.from}，数据未受影响，可稍后重试。` }
      if (sw.mode === 'reused-nonempty') return { note: `已切换为 ${sw.to}（目标目录已有内容，直接启用、未覆盖）。旧目录 ${sw.from} 原样保留。` }
      if (sw.mode === 'rename') return { note: `已切换为 ${sw.to}：自 ${sw.from} 移动 ${sw.files} 项完成（同盘移动）。如本机有多个 dsh 实例共享旧目录，请同步修改它们的设置。` }
      return { note: `已切换为 ${sw.to}：自 ${sw.from} 复制 ${sw.files} 项（跨盘复制为快照）。旧目录 ${sw.from} 保留未删，确认无误后可手动删除；若多个 dsh 实例共享旧目录，请同步修改其他实例的设置。` }
    },
  }
}

export interface RecallOptions {
  /** 混合召回开关（活配置 getter）：开则三路 RRF 融合 + 平滑衰减。 */
  hybridRecall?: () => boolean
  /** RRF 常数（活配置 getter）。 */
  rrfK?: () => number
  /** 语义召回开关（活配置 getter）：开则词法结果与向量余弦名次做 RRF 融合。 */
  semanticRecall?: () => boolean
  /** 语义相似度门槛（活配置 getter）。 */
  semanticMinScore?: () => number
  /** 语义索引实例（按工作区懒创建；未就绪/失败返回 undefined → 退化纯词法）。 */
  semanticIndex?: (workspace: string) => SemanticIndex | undefined
  /** 交叉编码精排开关（活配置 getter）：开则对融合结果前 N 条逐条判「有没有回答问题」。 */
  rerankRecall?: () => boolean
  /** 精排只看前 N 条（活配置 getter）。 */
  rerankTopN?: () => number
  /** 精排置信门槛（活配置 getter）：低于它的候选排到置信候选之后。 */
  rerankMinScore?: () => number
  /** 写入侧判重的精排门槛（活配置 getter）：双向取较小值 ≥ 它即判「库里已有」。 */
  dedupRerankScore?: () => number
}

/** 规则候选（2026-12-08 方案③「lesson → 可执行规则」）：dream 整理时把反复出现的
 *  教训抽象成一条可执行规则，提交到待审队列；用户 memory_pending approve 后才落库
 *  rules 层。写入侧永不直接改 rules，避免无人值守的整理轮悄悄改变全局行为准则。 */
function proposeRuleTool(dir: string): ToolDefinition {
  return {
    name: 'memory_propose_rule',
    description:
      '把你从多条 lesson 里提炼出的「以后都该这样做」的可执行规则放进待审队列，用户批准后才写入 rules 层。'
      + '只在整理轮（dream）里用；一次最多提 1~2 条，不要照抄某条 lesson 原文——必须抽象成可执行的做法。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['content'],
      properties: {
        content: { type: 'string', description: '规则正文（一句话，祈使句，可执行：做什么/不做什么/先做什么）' },
        keywords: {
          anyOf: [{ type: 'array', items: { type: 'string' } }, { type: 'string' }],
          description: '检索关键词 8-13 个（省略则自动提取）',
        },
        importance: { type: 'integer', description: '重要性 1-4（行为红线用 4）' },
        project: { type: 'string', description: '适用项目；全局适用填「全局」（默认）' },
        title: { type: 'string', description: '短标题（可选）' },
      },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['ok', 'queued'],
        properties: { ok: { type: 'boolean' }, queued: { type: 'integer' } },
      },
      render: (_args, value) => {
        const v = value as { queued?: unknown }
        return [{ type: 'text' as const, text: `已提交规则候选 #${String(v.queued ?? 0)}，等用户拍板。` }]
      },
    },
    async execute(args: unknown, exec: ToolRunContext) {
      refuseOrThrow('write', exec)
      const workspace = workspaceOf(exec)
      if (!workspace) throw new Error('memory_propose_rule: 无法确定工作区（会话无 cwd）')
      const db = getDb(workspace, dir)
      const parsed = args as { content?: unknown; keywords?: unknown; importance?: unknown; project?: unknown; title?: unknown }
      const content = typeof parsed.content === 'string' ? parsed.content.trim() : ''
      if (content.length < 4) throw new Error('memory_propose_rule: content 太短，至少写清一条可执行规则')
      const project = typeof parsed.project === 'string' && parsed.project.trim() !== '' ? parsed.project.trim() : '全局'
      const importance = Number.isInteger(parsed.importance) ? Math.max(1, Math.min(4, Number(parsed.importance))) : 3
      const keywords = normalizeKeywords(parsed.keywords)
      const title = typeof parsed.title === 'string' && parsed.title.trim() !== '' ? parsed.title.trim() : null
      const targetId = `rule:${createHash('sha1').update(content).digest('hex').slice(0, 16)}`
      const queued = db.insertPending({
        kind: 'create',
        level: 'rules',
        targetId,
        payload: {
          create: { level: 'rules', content, keywords, importance, project, title, source_session: sessionIdOf(exec) },
          preview: content.slice(0, 120),
        },
        sessionId: sessionIdOf(exec),
      })
      return { ok: true, queued }
    },
  }
}

export function registerMemoryTools(
  register: (t: ToolDefinition) => void,
  dir = '.dsh-meow',
  opts: { privacy?: boolean } & RecallOptions = {},
): void {
  // 门控判定器经 setMemoryToolGate 注入（apply 期设置；工具工厂签名保持不变）。
  register(rememberTool(dir, opts.privacy === true, {
    semanticRecall: opts.semanticRecall,
    semanticIndex: opts.semanticIndex,
    dedupRerankScore: opts.dedupRerankScore,
  }))
  register(searchTool(dir, {
    hybridRecall: opts.hybridRecall,
    rrfK: opts.rrfK,
    semanticRecall: opts.semanticRecall,
    semanticMinScore: opts.semanticMinScore,
    semanticIndex: opts.semanticIndex,
    rerankRecall: opts.rerankRecall,
    rerankTopN: opts.rerankTopN,
    rerankMinScore: opts.rerankMinScore,
  }))
  register(findSimilarTool(dir, {
    semanticRecall: opts.semanticRecall,
    semanticMinScore: opts.semanticMinScore,
    semanticIndex: opts.semanticIndex,
  }))
  register(readTool(dir))
  register(auditTool(dir, {
    semanticRecall: opts.semanticRecall,
    semanticIndex: opts.semanticIndex,
  }))
  register(restoreTool(dir))
  register(mergeTool(dir, {
    semanticRecall: opts.semanticRecall,
    semanticIndex: opts.semanticIndex,
  }))
  register(updateTool(dir, opts.privacy === true, {
    semanticRecall: opts.semanticRecall,
    semanticIndex: opts.semanticIndex,
  }))
  register(projectTool(dir))
  register(proposeRuleTool(dir))
  register(pendingTool(dir))
  register(homeTool())
}
