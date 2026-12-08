/**
 * meow-memory v2 — 会话开头注入。
 *
 * 结构（用户拍板）：soul/user 全量 + 记忆导引（project/topic 标题列表，
 * 正文模型自取）+ 第一条用户消息关键词命中 fact/lesson 短条目自动注入。
 * 无每轮注入——模型自己用 memory_search 深挖。
 *
 * 去重：.dsh-meow/sessions/<sessionId>.json 记录本会话注入过的 memory id，
 * 已注入不重复。
 */

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import type { Doc } from './bm25.js'
import { keywordHitScore, matchedHitTokens, search, tokenize } from './bm25.js'
import { fuseRankings, type SemanticRank } from './semantic.js'
import { selectDiverse, supersedeDedupe, taintPrefix, instructionalSignal } from './guard.js'
import { isGlobalProject, isGlobalScope, memoryDbPath, projectCovers, projectLabel, projectList, relativeTime, PROJECT_SUBCATEGORIES, type MemoryDb, type MemoryRow, type ProjectSubcategory } from './db.js'
import { fillTemplate, keyedValue } from './prompt-loader.js'

export interface InjectOptions {
  /** 关键词命中条数上限（fact/lesson 短条目）。 */
  hitTopK: number
  /** 导引里 project/topic 标题超长截断长度。 */
  titleMax: number
  /** 首轮画像条数上限（soul+user 合并池截 top N；0=全量）。 */
  profileMax: number
  /** #122：命中链路停用词扩展（内置中文功能词表拦不住的领域流程词，如「拍板」「测试」）。 */
  hitStopwords?: string[]
  /** 混合召回（#N）：命中链路衰减改平滑 salience——与 memory_search 同口径，默认关。 */
  hybridRecall?: boolean
  /** 命中注入块的正文字符预算（0=不限）。超预算的条目截断并留 memory_read 提示：
   *  命中条目长度参差不齐（库内 lesson 平均 266 字、最长 1300+），hitTopK=2 时理论上
   *  能一次塞进 2600 字——每轮都付，长期看是纯浪费。默认 1200。 */
  hitMaxChars?: number
  /** 上一条真实用户消息：短追问查询改写用（空=不启用改写）。 */
  previousText?: string
  /** 琐碎消息跳过命中链路（默认 false，调用方按配置传）。 */
  skipTrivial?: boolean
  /** 短追问查询改写（默认 false，调用方按配置传）。 */
  queryRewrite?: boolean
  /** 语义路（#semantic）：调用方先用 buildHitSemanticRanks 算好向量名次再传进来——
   *  本函数是同步的，向量必须先在 pre-step 的异步阶段备好。空/undefined = 纯词法。
   *  这是「意思一样、用词不同也能命中」真正落到每轮注入的地方：插件原本只有
   *  memory_search 接了语义，命中链路一直只看关键词，等于白加。 */
  semanticRanks?: SemanticRank[]
  /** 语义融合的 RRF 常数（与 memory_search 同口径）。 */
  rrfK?: number
  /** 语义路绝对门槛（相对门槛在 fuseRankings 内按最高分再收一次）。 */
  semanticMinScore?: number
  /** 注入配额（2026-12-08 方案④）：开启后先多取候选，再按 project 限额挑选，
   *  防止一个话题霸屏。离线回放不开，数字口径不变。 */
  diversity?: boolean
}

const DEFAULT_OPTS: InjectOptions = { hitTopK: 2, titleMax: 40, profileMax: 0, hitMaxChars: 1200 }

// ── 注入相关性闸门（2026-12-08 用户拍板「按这个方案改」，方案 ①②③）───────────
// 背景：词法路「分够就进」，语义路只补位排序、不淘汰词法命中，最终 hitTopK 直接注入，
// 没有任何总闸 → 抽样 18 条注入里有 2 条与本轮无关。
//
// ① 覆盖率闸：词法覆盖率 < 0.2（只在长条目上蹭到一两成 token）、没有 ≥3 字符 token
//    （ASCII 标识符：端口/型号/dsh 这类）、且语义也没到 0.45 → 丢弃。阈值不用 0.5：回放
//    107 条历史消息，0.5 会砍掉 75% 注入（159/212），其中含「github.com TLS 不可用」这类
//    正确答案。语义 0.45 以上不适用本闸（那是语义路给的「正题」证据：如「你能做脚本改吗」
//    命中 .cmd 一键脚本经验，sem 0.492、覆盖率只有 0.167）。
// ② 泛词闸：命中 token 全是泛词（配置/恢复/查询/完整…）→ 这些词只加权、不算触发，
//    必须另有项目名/专有名词支撑，或语义分 ≥GATE_SEMANTIC_MIN（0.5），才允许注入。
// ③ 弱语义闸（2026-12-08 实测未启用，见下）：语义 0.45~0.5 且词法覆盖率 <0.6 判无关。
//    回放实测只多砍 9 条（54 vs 45），但砍掉的都是语义路唯一命中的正题：
//    「你能做脚本改吗？」→ Windows .cmd 一键脚本经验（sem 0.492）、
//    「看下 10 的完整配置」→ 配置改动前先整份备份（sem 0.451），
//    属于「为了少一条噪声丢一条干活能力」，违背用户「我要的是干活能力」。故只保留 ①②。
//    语义分 0（未进语义名次）绝不判弱：GitHub TLS 那条就是这样被误杀的。
const GATE_SEMANTIC_MIN = 0.5
const GATE_COVERAGE_MIN = 0.2
const GENERIC_HIT_TOKENS = new Set<string>([
  '配置', '恢复', '查询', '完整', '检查', '备份', '更新', '安装', '文件', '数据',
  '功能', '设置', '参数', '服务', '问题', '日志', '时间',
])

/** 琐碎消息判定（命中链路跳过用）：「好的」「继续」「嗯」这类确认/寒暄、斜杠命令、
 *  纯标点或单字输入——它们不携带任何检索意图，跑一遍全库打分只会白烧 CPU，
 *  偶尔还会因为「好」这类高频字撞出无关命中。精确整句匹配，不做包含判断
 *  （「继续改第三条」是真实指令，必须照常检索）。 */
const TRIVIAL_REPLIES = new Set([
  '好', '好的', '好哒', '好滴', '行', '行吧', '可以', '好吧', '嗯', '嗯嗯', '哦', '噢', '喔',
  'ok', 'okay', 'ok了', '收到', '知道了', '明白', '明白了', '了解', '懂了',
  '谢谢', '谢谢你', '谢了', '多谢', '感谢', '继续', '继续吧', '接着来', '再来', '往下',
  '对', '是的', '没错', '不用了', '没了', '没有了', '先这样', '就这样', '知道了谢谢',
  '哈哈哈', '哈哈', '笑死', '在吗', '在不在', 'test', '测试',
])

export function isTrivialMessage(text: string): boolean {
  const trimmed = text.trim()
  if (trimmed === '') return true
  if (trimmed.startsWith('/')) return true // 斜杠命令：不是自然语言检索意图
  const bare = trimmed.replace(/[\s。，、！？…~—·,.!?~]+/g, '')
  if (bare.length <= 1) return true // 单字或纯标点
  return TRIVIAL_REPLIES.has(bare.toLowerCase())
}

/** 短追问查询改写：把「那第二个呢」「这个再改改」这类脱离上文的指代句，拼上本轮
 *  之前的最后一条真实用户消息，检索才有足够的词面/语义信号。仅当本句很短
 *  （去空白后 ≤8 字或分词后 ≤2 个词）且上一句存在时启用；独立完整的问题原样返回，
 *  绝不因为历史而漂移。返回的串只用于检索，不改写用户消息本身。 */
export function rewriteShortQuery(text: string, previousText: string): string {
  const current = text.trim()
  const previous = previousText.trim()
  if (previous === '' || current === '') return current
  const bare = current.replace(/[\s。，、！？…~—·,.!?~]+/g, '')
  const tokens = tokenize(current)
  if (bare.length > 8 && tokens.length > 2) return current // 自身已够长，保持原样
  const context = previous.length > 60 ? previous.slice(0, 60) : previous
  return `${context} ${current}`
}

export function sessionsFile(workspace: string, sessionId: string, dir = '.dsh-meow'): string {
  // 会话 id 可能含 Windows 文件名非法字符（#56：飞书桥 lark-link:dm:…:0 的冒号）——
  // 读写全部 ENOENT。非安全字符做百分号编码：确定性（跨重启同 id 同文件）、无碰撞
  // （% 编码与原字符不重叠）、安全字符原样（既有会话文件不失效）。
  const safe = sessionId.replace(/[^A-Za-z0-9._-]/g, (ch) => `%${ch.charCodeAt(0).toString(16).toUpperCase().padStart(2, '0')}`)
  return join(workspace, dir, 'sessions', `${safe}.json`)
}

/** 会话记忆可见集：injected=注入过的，searched=search/find_similar 返回过的，
 *  accessed=memory_read 读过的（v0.17.0，dream 第一轮清单的"查阅"源）。
 *  前两者是"本会话上下文里已经出现过的记忆"，检索时应排除（省 token、扩大检索面）；
 *  accessed 只服务 dream 扫尾范围（读过的条目该被复查），不参与命中去重。 */
export interface SessionSeen {
  injected: string[]
  searched: string[]
  accessed: string[]
  /** 本会话写工具落库过的记忆 id（v0.23.0）：memory_remember（新建/合并）与
   *  memory_update（实际写入）成功后记录，子代理代写归父窗口文件（source_session 同源）。
   *  压缩重注入第三块数据源；releaseSeen 不清（同 projectsQueried，正是重注入数据源）。 */
  written: string[]
  /** 本会话 AI 调 memory_project 查阅过的项目名（v0.21.0，按查询顺序、去重、
   *  最多保留 MAX_REINJECT_PROJECTS 个最近项）：会话压缩后重注入项目全景的清单。
   *  '全局' 不记（全局 soul/user/rules 已在快照层，非项目）；多项目参数按逗号拆开记。 */
  projectsQueried: string[]
  /** 压缩成功落地后置 true（v0.21.0）：下一个含真实用户消息的 pre-step 注入
   *  压缩重注入块（长期记忆快照 + 项目全景），随后清回 false。 */
  reinjectPending: boolean
  /** 当前 project 锚定（最近一次带 project 参数的 memory 工具调用）：命中检索限定"全局+当前项目"。 */
  currentProject: string | null
  /** 整理轮归档回执（2026-12-06）：本窗口 dream 收尾时写一次，下一条含真实用户消息的
   *  注入里报一行「本次归档 N 条（其中重要 M 条）」，随后清空。归档是不可逆的静默操作，
   *  用户事后只能靠回执知道「我的记忆被收走了多少」。 */
  archiveReceipt: ArchiveReceipt | null
}

/** 归档回执载荷：archived=本次归档条数，important=其中 importance≥3 的条数。 */
export interface ArchiveReceipt {
  archived: number
  important: number
  at: number
}

/** projectsQueried 保留上限：压缩重注入的项目全景个数上限（防极端会话注入膨胀）。 */
export const MAX_REINJECT_PROJECTS = 8

/** written 保留上限：压缩重注入"本会话写过的记忆"条数上限（防极端会话注入膨胀）。 */
export const MAX_REINJECT_WRITTEN = 20

function readSeenFile(workspace: string, sessionId: string, dir: string): SessionSeen {
  try {
    const text = readFileSync(sessionsFile(workspace, sessionId, dir), 'utf8')
    const parsed = JSON.parse(text) as Record<string, unknown>
    return {
      injected: Array.isArray(parsed.injected) ? parsed.injected.filter((x): x is string => typeof x === 'string') : [],
      searched: Array.isArray(parsed.searched) ? parsed.searched.filter((x): x is string => typeof x === 'string') : [],
      accessed: Array.isArray(parsed.accessed) ? parsed.accessed.filter((x): x is string => typeof x === 'string') : [],
      written: Array.isArray(parsed.written) ? parsed.written.filter((x): x is string => typeof x === 'string') : [],
      projectsQueried: Array.isArray(parsed.projectsQueried) ? parsed.projectsQueried.filter((x): x is string => typeof x === 'string') : [],
      reinjectPending: parsed.reinjectPending === true,
      currentProject: typeof parsed.currentProject === 'string' && parsed.currentProject.length > 0 ? parsed.currentProject : null,
      archiveReceipt: readReceipt(parsed.archiveReceipt),
    }
  } catch {
    return { injected: [], searched: [], accessed: [], written: [], projectsQueried: [], reinjectPending: false, currentProject: null, archiveReceipt: null }
  }
}

/** 归档回执解析：字段缺失/类型不对一律当没有（旧会话文件没有这个键）。 */
function readReceipt(raw: unknown): ArchiveReceipt | null {
  if (raw === null || typeof raw !== 'object') return null
  const r = raw as { archived?: unknown; important?: unknown; at?: unknown }
  const archived = Number(r.archived)
  const important = Number(r.important)
  if (!Number.isFinite(archived) || archived <= 0) return null
  return {
    archived: Math.round(archived),
    important: Number.isFinite(important) && important > 0 ? Math.round(important) : 0,
    at: Number.isFinite(Number(r.at)) ? Number(r.at) : Date.now(),
  }
}

/** 统一写 sessions/<id>.json（全部字段一次写全——新增字段只改这里，防散落漏写）。 */
function writeSeenFile(workspace: string, sessionId: string, seen: SessionSeen, dir: string): void {
  const file = sessionsFile(workspace, sessionId, dir)
  mkdirSync(dirname(file), { recursive: true })
  writeFileSync(file, JSON.stringify({
    injected: seen.injected,
    searched: seen.searched,
    accessed: seen.accessed,
    written: seen.written,
    projectsQueried: seen.projectsQueried,
    reinjectPending: seen.reinjectPending,
    currentProject: seen.currentProject,
    archiveReceipt: seen.archiveReceipt,
  }), 'utf8')
}

/** 读归档回执（本窗口整理轮留下的），无则 null。 */
export function readArchiveReceipt(workspace: string, sessionId: string, dir = '.dsh-meow'): ArchiveReceipt | null {
  return readSeenFile(workspace, sessionId, dir).archiveReceipt
}

/** 写归档回执（dream 收尾调用）：下一条含真实用户消息的注入报一次，随后被
 *  takeArchiveReceipt 清掉——归档不可逆，用户至少要被告知"收走了多少"。 */
export function setArchiveReceipt(workspace: string, sessionId: string, receipt: ArchiveReceipt | null, dir = '.dsh-meow'): void {
  const seen = readSeenFile(workspace, sessionId, dir)
  seen.archiveReceipt = receipt
  writeSeenFile(workspace, sessionId, seen, dir)
}

/** 取走归档回执（读后即清）：命中注入里报一行就够，不重复打扰。 */
export function takeArchiveReceipt(workspace: string, sessionId: string, dir = '.dsh-meow'): ArchiveReceipt | null {
  const seen = readSeenFile(workspace, sessionId, dir)
  const receipt = seen.archiveReceipt
  if (receipt === null) return null
  seen.archiveReceipt = null
  writeSeenFile(workspace, sessionId, seen, dir)
  return receipt
}

/** 读本会话已注入 id 列表（文件不存在返回空数组）。 */
export function readInjected(workspace: string, sessionId: string, dir = '.dsh-meow'): string[] {
  return readSeenFile(workspace, sessionId, dir).injected
}

/** 追加写入已注入 id。 */
export function markInjected(workspace: string, sessionId: string, ids: string[], dir = '.dsh-meow'): void {
  if (ids.length === 0) return
  const seen = readSeenFile(workspace, sessionId, dir)
  const set = new Set(seen.injected)
  for (const id of ids) set.add(id)
  seen.injected = [...set]
  writeSeenFile(workspace, sessionId, seen, dir)
}

/** 本会话全部"已见" id（注入 + 检索 + 查阅），dream 第一轮清单范围 + 检索排除用。 */
export function readSeen(workspace: string, sessionId: string, dir = '.dsh-meow'): Set<string> {
  const s = readSeenFile(workspace, sessionId, dir)
  return new Set([...s.injected, ...s.searched, ...s.accessed])
}

/** 追加已检索返回的 id（memory_search / memory_find_similar 命中后调用）。 */
export function markSearched(workspace: string, sessionId: string, ids: string[], dir = '.dsh-meow'): void {
  if (ids.length === 0) return
  const seen = readSeenFile(workspace, sessionId, dir)
  const set = new Set(seen.searched)
  for (const id of ids) set.add(id)
  seen.searched = [...set]
  writeSeenFile(workspace, sessionId, seen, dir)
}

/** 追加 memory_read 读过的 id（v0.17.0）：dream 第一轮"查阅过"源。
 *  只由 memory_read 单条读取触发；memory_project 全景不标记（第三轮项目总结专门复查）。 */
export function markAccessed(workspace: string, sessionId: string, ids: string[], dir = '.dsh-meow'): void {
  if (ids.length === 0) return
  const seen = readSeenFile(workspace, sessionId, dir)
  const set = new Set(seen.accessed)
  for (const id of ids) set.add(id)
  seen.accessed = [...set]
  writeSeenFile(workspace, sessionId, seen, dir)
}

/** 追加本会话写工具落库过的 id（v0.23.0）：memory_remember（新建/合并）与
 *  memory_update（实际写入）成功后调用。重复写入移到末尾（最近优先），
 *  超过 MAX_REINJECT_WRITTEN 淘汰最旧的。 */
export function markWritten(workspace: string, sessionId: string, ids: string[], dir = '.dsh-meow'): void {
  if (ids.length === 0) return
  const seen = readSeenFile(workspace, sessionId, dir)
  const ordered = seen.written.filter((id) => !ids.includes(id))
  ordered.push(...ids)
  seen.written = ordered.slice(-MAX_REINJECT_WRITTEN)
  writeSeenFile(workspace, sessionId, seen, dir)
}

/** 读本会话写过的记忆 id 清单（压缩重注入第三块 + dream 第一轮清单用）。 */
export function readWritten(workspace: string, sessionId: string, dir = '.dsh-meow'): string[] {
  return readSeenFile(workspace, sessionId, dir).written
}

/** 记录 memory_project 查阅过的项目（v0.21.0）：压缩重注入清单。
 *  全局标记（isGlobalProject，语言感知）/空串跳过；多项目参数按逗号拆开逐个记；
 *  重复查询移到末尾（最近优先）；超过 MAX_REINJECT_PROJECTS 淘汰最旧的。 */
export function markProjectQueried(workspace: string, sessionId: string, project: string, dir = '.dsh-meow'): void {
  const names = project.split(',').map((p) => p.trim()).filter((p) => p.length > 0 && !isGlobalProject(p))
  if (names.length === 0) return
  const seen = readSeenFile(workspace, sessionId, dir)
  const ordered = seen.projectsQueried.filter((p) => !names.includes(p))
  ordered.push(...names)
  seen.projectsQueried = ordered.slice(-MAX_REINJECT_PROJECTS)
  writeSeenFile(workspace, sessionId, seen, dir)
}

/** 读本会话查阅过的项目清单（压缩重注入用；文件不存在返回空数组）。 */
export function readProjectQueried(workspace: string, sessionId: string, dir = '.dsh-meow'): string[] {
  return readSeenFile(workspace, sessionId, dir).projectsQueried
}

/** 压缩成功落地后置位（compaction/end 无 error 时调用）：下一个含真实用户消息的
 *  pre-step 注入压缩重注入块。 */
export function markReinjectPending(workspace: string, sessionId: string, dir = '.dsh-meow'): void {
  const seen = readSeenFile(workspace, sessionId, dir)
  if (seen.reinjectPending) return
  seen.reinjectPending = true
  writeSeenFile(workspace, sessionId, seen, dir)
}

/** 清除重注入待办（重注入块注入完成后调用；幂等）。 */
export function clearReinjectPending(workspace: string, sessionId: string, dir = '.dsh-meow'): void {
  const seen = readSeenFile(workspace, sessionId, dir)
  if (!seen.reinjectPending) return
  seen.reinjectPending = false
  writeSeenFile(workspace, sessionId, seen, dir)
}

/** 读重注入待办标记。 */
export function isReinjectPending(workspace: string, sessionId: string, dir = '.dsh-meow'): boolean {
  return readSeenFile(workspace, sessionId, dir).reinjectPending
}

/** 释放本会话已见记录（收到会话压缩信号后调用）：清空 injected/searched，
 *  允许之前注入/检索过的记忆被再次命中提取——压缩后它们的内容已不在上下文里。
 *  accessed 不清（用户拍板 2026-08-25）：它只服务 dream 扫尾范围、没有去重功能，
 *  清掉纯丢信息——长窗口压缩前读过的条目恰恰最该被 dream 复查。
 *  当前 project 锚定保留（与可见性无关）；projectsQueried/written/reinjectPending 保留
 *  （它们正是压缩重注入的数据源，见 buildReinjection）。 */
export function releaseSeen(workspace: string, sessionId: string, dir = '.dsh-meow'): void {
  const seen = readSeenFile(workspace, sessionId, dir)
  seen.injected = []
  seen.searched = []
  writeSeenFile(workspace, sessionId, seen, dir)
}

/** 读当前 project 锚定（最近一次带 project 参数的 memory 工具调用）；未锚定返回 null。 */
export function getCurrentProject(workspace: string, sessionId: string, dir = '.dsh-meow'): string | null {
  return readSeenFile(workspace, sessionId, dir).currentProject
}

/** 锚定当前 project：memory 工具调用带 project 参数时更新会话状态（命中检索用它，免扫历史）。 */
export function setCurrentProject(workspace: string, sessionId: string, project: string, dir = '.dsh-meow'): void {
  const seen = readSeenFile(workspace, sessionId, dir)
  seen.currentProject = project
  writeSeenFile(workspace, sessionId, seen, dir)
}

function toDocs(rows: MemoryRow[]): Doc[] {
  return rows.map((r) => ({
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
}

function shortTitle(row: MemoryRow, max: number): string {
  const t = row.title?.trim()
  if (t) return t.length > max ? t.slice(0, max) + '…' : t
  const c = row.content.replace(/\s+/g, ' ').trim()
  return c.length > max ? c.slice(0, max) + '…' : c
}
/* v8 ignore next -- 保留工具函数（历史/调试用），当前导引不再截断标题 */
void shortTitle

/** 画像层（soul/user）索引化阈值（2026-12-07 用户拍板「折中」）：
 *  > 该长度的条目不再整段注入，只注入「含数字/禁令关键词的那一句」+ 行尾 [id8]，
 *  正文用 memory_read 取。实测画像层 10565 字 → 4523 字（省 57%），
 *  关键条件保留 65/67；准则层（rules）不索引，永远全文。 */
const PROFILE_INDEX_LIMIT = 64

/** 条目里最该被看见的一句：按「数字/禁令词」命中数挑，同分取靠前的。 */
function keySentence(content: string): string {
  const re = /不要|必须|禁止|除非|仅|只有|不得|一律|绝不|不许|先问|原话|偏好|\d{2,}/g
  const sents = content.split(/(?<=[。；！\n])/).map((s) => s.trim()).filter(Boolean)
  if (sents.length === 0) return content.slice(0, PROFILE_INDEX_LIMIT)
  let best = sents[0]
  let bestScore = -1
  for (const s of sents) {
    const score = (s.match(re) ?? []).length
    if (score > bestScore) {
      bestScore = score
      best = s
    }
  }
  const flat = best.replace(/\s+/g, ' ')
  if (flat.length <= PROFILE_INDEX_LIMIT) return flat
  // 超长单句：优先断在 64 字内最后一个逗号/顿号/分号处，避免把条件从句拦腰截断。
  const cut = flat.slice(0, PROFILE_INDEX_LIMIT)
  const lastPause = Math.max(cut.lastIndexOf('，'), cut.lastIndexOf('、'), cut.lastIndexOf('；'), cut.lastIndexOf(';'))
  const cutAt = lastPause >= 24 ? lastPause + 1 : PROFILE_INDEX_LIMIT
  // 64 字内若把「不要/必须/禁止…」这类禁令词切在外面，最多再放 45 字把它捞回来（上限 110 字）。
  const banned = /不要|必须|禁止|除非|不得|一律|绝不|不许|先问/g
  for (const mt of flat.matchAll(banned)) {
    const end = (mt.index ?? 0) + mt[0].length
    if (end > cutAt && end <= 110) return flat.slice(0, end) + '…'
    if (end > 110) break
  }
  return flat.slice(0, cutAt)
}

/** 项目待办摘要（2026-12-08 用户拍板 ①）：project 层的 todo 与「高优近期 ops」压成一句进
 *  首轮块。其余子类（overview/decisions/quotes/structure）仍只在 memory_project /
 *  memory_search 显式取用时出现——265 条长文本全进首轮块会挤掉画像层。 */
const PROJECT_DIGEST_TODO_MAX = 12
const PROJECT_DIGEST_OPS_MAX = 6
const PROJECT_DIGEST_OPS_WINDOW_MS = 14 * 24 * 60 * 60 * 1000

/** project 条目里该进命中候选池的子类：todo 全部 + importance≥3 且 14 天内更新过的 ops。
 *  事故现场（2026-12-07 edge-backup）：「恢复缺 -ProfileRoot、演练没做」写在 project/todo，
 *  每消息命中够不着，用户追问时只能干瞪眼。 */
export function isHitVisibleProject(row: MemoryRow): boolean {
  if (row.subcategory === 'todo') return true
  return row.subcategory === 'ops' && row.importance >= 3 && Date.now() - row.updated_at <= PROJECT_DIGEST_OPS_WINDOW_MS
}

/** 首轮块「项目待办」段的行：todo 取前 12、ops 取前 6，各自按 importance→updated_at 降序。 */
export function projectDigestRows(db: MemoryDb): MemoryRow[] {
  const rows = db.list('project', { status: 'active' }).filter((r) => isHitVisibleProject(r))
  const byRank = (a: MemoryRow, b: MemoryRow): number => b.importance - a.importance || b.updated_at - a.updated_at
  return [
    ...rows.filter((r) => r.subcategory === 'todo').sort(byRank).slice(0, PROJECT_DIGEST_TODO_MAX),
    ...rows.filter((r) => r.subcategory === 'ops').sort(byRank).slice(0, PROJECT_DIGEST_OPS_MAX),
  ]
}

/** 画像层索引化例外（2026-12-08 用户拍板 ②）：列举型 / 禁令在尾部的条目整段注入。
 *  实测（60 条被压的画像里）：0mwy4rk7「DNS 十七条要求」只剩①、0mwy83te 切掉「宁可占空间
 *  也要保留完整日志」、0mwzo8ww 切掉「改了但界面没反映等于没做」——操作性内容全丢。
 *  两个信号即可判定：①正文带 ①-⑳ 或 markdown 列表行；②正文含禁令词而关键句没带上它。 */
const PROFILE_BAN_WORDS = /不要|必须|禁止|一律|绝不|不得|不许|先问|只能|必须/
export function shouldIndexProfile(content: string): boolean {
  if (content.length <= PROFILE_INDEX_LIMIT) return false
  if (/[①-⑳]/.test(content)) return false
  if (/(^|\n)\s*[-*]\s+\S/.test(content)) return false
  const sentence = keySentence(content)
  if (PROFILE_BAN_WORDS.test(content) && !PROFILE_BAN_WORDS.test(sentence)) return false
  return true
}

/**
 * 构造长期记忆快照正文（buildInjection / buildReinjection 共用）：
 *   顶格「===== 长期记忆 =====」→ 【关于你】(soul) / 【关于user】/ 【设计原则】/ 【记忆导引】(两行)。
 * 不含结束标记与「本轮用户prompt：」尾巴（两链路各自拼装），也不做已见记账（调用方负责）。
 * @returns null = 只有标题头，无任何可注入内容。
 */
function buildInjectionBody(
  db: MemoryDb,
  o: InjectOptions,
): { body: string; injectedIds: string[] } | null {
  // 框架词外置（v0.19.0）：labels.md 的 inject.* 键；记忆条目正文本身是数据不是文案，不外置。
  const lbl = (key: string, params?: Record<string, string>): string => fillTemplate(keyedValue('labels', key), params)
  const soulAll = db.list('soul', { status: 'active' })
  const userAll = db.list('user', { status: 'active' })
  // 首轮画像条数上限（profileMax，0=全量默认）：画像层增长 1-2 条/天、dream 修剪追不上
  // （反馈实测 user 层 56 条 1.45 万字全量进首轮）——首轮快照是唯一无上限注入路径。
  // soul+user 合并一个池，importance 降序 → 同重要性 updated_at 新→旧 → created_at 新→旧，
  // 截 top N。只作用于画像层：rules 区不受影响（已有 全局+importance≥2 双门槛，是行为
  // 准则，不该被条数预算挤掉）。展示分区不变：survivors 按原【关于你】/【关于user】渲染。
  // 被截条目不记 injected——保持"未见过"，memory_search 显式传 level 仍可检索到。
  let soul = soulAll
  let user = userAll
  if (o.profileMax > 0 && soulAll.length + userAll.length > o.profileMax) {
    const kept = [...soulAll, ...userAll]
      .sort((a, b) =>
        b.importance - a.importance
        || b.updated_at - a.updated_at
        || b.created_at - a.created_at)
      .slice(0, o.profileMax)
    soul = kept.filter((r) => r.level === 'soul')
    user = kept.filter((r) => r.level === 'user')
  }

  const lines: string[] = [lbl('inject.title'), '']
  const injected: string[] = []

  /** @param indexMode 画像层索引化：超 PROFILE_INDEX_LIMIT 的条目只给关键句，
   *  且**不记 injected**——这样命中链路仍可用全文再注入它（否则模型永远只见摘要）。 */
  let indexedCount = 0
  const pushEntries = (label: string, rows: MemoryRow[], indexMode = false) => {
    if (rows.length === 0) return
    lines.push(lbl('inject.sectionFormat', { label }))
    for (const r of rows) {
      if (indexMode && shouldIndexProfile(r.content)) {
        lines.push(`- ${keySentence(r.content)}  [${r.id.slice(0, 8)}]`)
        indexedCount++
        continue
      }
      lines.push(`- ${r.content}`)
      injected.push(r.id) // 正文已注入 → 记入已见（命中链路不再重复注入）
    }
    lines.push('')
  }

  pushEntries(lbl('inject.aboutYou'), soul, true)
  pushEntries(lbl('inject.aboutUser'), user, true)

  // 设计原则（rules）：注入「全局适用（未标记 null / 空串 / 全局标记「全局」「global」）
  // 且 importance≥2」的——少而精的命令式准则。
  // 2026-09-19 口径修复（用户拍板）：此前只认 project === null，而文档（tools.md /
  // system-guide.md / dream-atomic.md）教模型写"全局"——按文档写的准则反而永不注入。
  const globalRules = db.list('rules', { status: 'active' }).filter((r) => isGlobalScope(r.project) && r.importance >= 2)
  pushEntries(lbl('inject.rules'), globalRules)

  // 项目待办（2026-12-08 用户拍板 ①）：project 层的 todo 与高优近期 ops 压成一句 + [id8]
  // 进首轮块。写这句的理由是事故本身：EDGE 恢复缺 -ProfileRoot / 演练没做 躺在
  // project/todo 里，首轮块没有、每消息命中又够不着，用户追问时我只能干瞪眼。
  // 不记 injected——命中链路仍可把整条注入出来（这里只是一句索引）。
  const digest = projectDigestRows(db)
  if (digest.length > 0) {
    lines.push(lbl('inject.todoSection'))
    for (const r of digest) {
      lines.push(`- [${r.project ?? ''}] ${keySentence(r.content)}  [${r.id.slice(0, 8)}]`)
    }
    lines.push('')
  }

  if (indexedCount > 0) {
    lines.push(lbl('inject.indexHint'), '')
  }

  // 记忆导引：说明 + 项目列表（正文/标题一律自取，不列）。
  // titleMax 落地（2026-09-10）：schema/设置页一直承诺「导引里项目名的截断长度」，
  // 此前是死配置（shortTitle 被 void）。这里按承诺截断项目名——只影响导引一行展示，
  // 记忆条目正文/标题依旧不截断（v0.19.0 拍板不变）。
  const projectNames = db.listProjectNames()
  if (projectNames.length > 0) {
    const max = o.titleMax
    const shown = projectNames.map((n) => (n.length > max ? n.slice(0, max) + '…' : n))
    lines.push(lbl('inject.sectionFormat', { label: lbl('inject.guide') }))
    lines.push(lbl('inject.guideSearchLine'))
    lines.push(lbl('inject.guideProjectLine'))
    lines.push(lbl('inject.guideProjects', { list: shown.join(' / ') }))
    lines.push('')
  }

  if (lines.length <= 2) return null // 只有标题头，无任何内容
  // #115：快照尾部加硬边界。注入是 role=user 的独立消息贴在真实用户消息前，此前
  // 块尾是数据行（"用户的所有 project：…"）且与用户消息之间零边界——模型把记忆块
  // 与陈述式需求连读，判"本轮无任务"（真机实测）。结束分隔 + 一句边界声明收尾。
  lines.push(lbl('inject.end'))
  lines.push(lbl('inject.boundary'))
  return { body: lines.join('\n').trimEnd(), injectedIds: injected }
}

/**
 * 构造首轮长期记忆注入块（用户拍板格式，PR #10 起为独立 plugin snapshot 正文）：
 *   顶格「===== 长期记忆 =====」→ 【关于你】(soul) / 【关于user】/ 【设计原则】/ 【记忆导引】(两行)。
 *   不再拼接结束标记与「本轮用户prompt：」尾巴——正文作为独立消息插在真实用户消息前，
 *   用户 prompt 保持原样（防会话标题污染；旧格式历史会话由前端折叠兼容）。
 * 首轮只注入长期记忆，不做关键词命中（命中链路从第二轮起，见 buildHitInjection）；
 * 正文注入的 id 记入已见（命中链路不再重复注入它们）。
 * @returns { text, injectedIds }；无任何可注入内容返回 null。
 */
export function buildInjection(
  db: MemoryDb,
  workspace: string,
  sessionId: string,
  _firstUserText: string = '',
  opts: Partial<InjectOptions> = {},
  dir = '.dsh-meow',
): { text: string; injectedIds: string[] } | null {
  const o = { ...DEFAULT_OPTS, ...opts }
  const built = buildInjectionBody(db, o)
  if (built === null) return null
  const text = built.body
  if (built.injectedIds.length > 0) markInjected(workspace, sessionId, built.injectedIds, dir)
  return { text, injectedIds: built.injectedIds }
}

/** 框架词（labels.md）：项目全景段落里的短词随语言包走（PR #6 外置，zh 值逐字不变）。 */
const lbl = (key: string, params?: Record<string, string>): string => fillTemplate(keyedValue('labels', key), params)
/** 子标签 → 注入段落标题（文案外置：labels.md 的 project.section.*）。 */
const sectionTitle = (sub: ProjectSubcategory): string => lbl(`project.section.${sub}`)

/** 组内排序：记忆时间戳（updated_at）旧→新，相同按创建时间；null 视为最旧。 */
function sortByUpdatedAt(list: MemoryRow[]): MemoryRow[] {
  return [...list].sort((a, b) => (a.updated_at ?? 0) - (b.updated_at ?? 0) || a.created_at - b.created_at)
}

/** 项目全景条目行（原文视图）：归属 + 完整 id + 绝对/相对时间戳，第二行完整内容。
 *  归属显示：'全局'=真全局；null=未标记（可能是数据 bug）；多值 join '/'。 */
function fmtProjectRow(r: MemoryRow): string {
  const abs = new Date(r.updated_at).toISOString().slice(0, 16).replace('T', ' ')
  return `[${projectLabel(r.project)} : ${r.level}] [${r.id}] ${abs} [${relativeTime(r.updated_at)}]\n${r.content}`
}

/**
 * 构造项目全景注入段落（memory_project 工具与压缩重注入共用，v0.21.0 从 tools.ts 迁入）：
 * 【项目：X】+ 项目设计原则(rules，放最前——规则优先于事实) + 各子标签分组
 * （组内按记忆时间戳旧→新；todo 含已完成最近 5 条）+ 检索说明尾注。
 * 非 todo 子标签只取 active；条目正文本身是数据，不做文案外置。
 * @returns null = 项目无任何可注入段落（active 条目与已完成 todo 皆空）。
 */
/** 内部构造：段落文本 + 段内出现过的全部条目 id（压缩重注入第三块按此去重，防同块重复展示）。 */
function buildProjectSection(db: MemoryDb, workspace: string, project: string, dir: string): { text: string; ids: string[] } | null {
  // 项目视图按名单语义匹配（#61）：project 字段写多项目名（'dsh,femo'）的条目，
  // 在任一名单项目的视图都该可见——SQL 精确等值会把两边都漏掉。全局标记/未标记
  // projectList 为空、不命中任何具体项目名，保持「全局内容走快照层」的原语义。
  const rows = db.list('project').filter((r) => projectList(r.project).includes(project))
  const ids: string[] = []
  const render = (list: MemoryRow[]): string => {
    for (const r of list) ids.push(r.id)
    return list.map(fmtProjectRow).join('\n')
  }
  const active = rows.filter((r) => r.status === 'active')
  // todo 已完成：stale 且 updated_at 非空，按 updated_at 取最近 5 条（展示仍按旧→新）。
  const done = sortByUpdatedAt(
    rows
      .filter((r) => r.subcategory === 'todo' && r.status === 'stale' && r.updated_at !== null)
      .sort((a, b) => (b.updated_at ?? 0) - (a.updated_at ?? 0))
      .slice(0, 5),
  )
  const bySub = new Map<ProjectSubcategory, MemoryRow[]>()
  for (const r of active) {
    const sub = r.subcategory ?? 'overview' // 早期无子类条目归概述组
    const list = bySub.get(sub) ?? []
    list.push(r)
    bySub.set(sub, list)
  }
  const sections: string[] = []
  // 项目设计原则（rules，project 特定）：放最前——规则优先于事实。
  const projectRules = sortByUpdatedAt(
    db.list('rules').filter((r) => projectList(r.project).includes(project) && r.status === 'active'),
  )
  if (projectRules.length > 0) {
    sections.push(`${lbl('inject.rules')}\n${render(projectRules)}`)
  }
  for (const sub of PROJECT_SUBCATEGORIES) {
    if (sub === 'todo') {
      const todos = sortByUpdatedAt(bySub.get('todo') ?? [])
      if (todos.length === 0 && done.length === 0) continue
      const lines = [sectionTitle('todo')]
      if (done.length > 0) {
        lines.push(lbl('project.todoDone'))
        for (const r of done) {
          ids.push(r.id)
          lines.push(fmtProjectRow(r))
        }
      }
      if (todos.length > 0) {
        lines.push(lbl('project.todoOpen'))
        for (const r of todos) {
          ids.push(r.id)
          lines.push(fmtProjectRow(r))
        }
      }
      sections.push(lines.join('\n'))
    } else {
      const list = sortByUpdatedAt(bySub.get(sub) ?? [])
      if (list.length === 0) continue
      sections.push(`${sectionTitle(sub)}\n${render(list)}`)
    }
  }
  if (sections.length === 0) return null
  const dbPath = memoryDbPath(workspace, dir)
  const text = [
    lbl('project.header', { name: project }),
    '',
    sections.join('\n\n'),
    '',
    '——',
    '说明：此处只提供 active 的记忆。',
    `如果你想看非 active 条目（archived=删除 / stale=完结），或某条记忆的具体时间戳（记忆时间戳=该窗口 dream 封存时刻）、记忆来源（source_session）、重要性、关键词等元数据，可以直接去搜记忆库 SQLite：${dbPath}`,
    '（库内结构：七层表 soul/user/project/fact/lesson/topic/rules，字段含 id/title/content/importance/keywords/status/corrected/project/subcategory/goal/source_session/created_at/updated_at（记忆时间戳=最后更新时间）/last_accessed_at/editHistory_infoFrom；另有 dream_log 整理留痕表、windows 窗口时间表；也可按 id 用 memory_read 看单条完整元数据）',
    'editHistory_infoFrom = 编辑史：每次编辑追加一条事件（分号分隔），格式「场景-动作-会话短id-turn(n)」或「场景-动作-会话短id-turnRange(a,b)」。场景 jot=随手记/reflect=反思/dream=整理；动作 remember=memory_remember 写入（新建或合并）/update=memory_update 改字段/archive=归档/stale=完结。turn(n)=第 n 轮随手写下、出处即该轮；turnRange(a,b)=第 b 轮（反思/dream 处理轮）整理了素材第 a 到 b-1 轮（含头不含尾，b 本身不是素材）。会话短 id=会话 id 剥 "session-" 前缀取前 8 位。',
    `如果你想了解未被记录的更多细节，可以直接去搜会话历史目录（dsh 的 session 日志，位置由 DSH_HOME 决定，默认 ~/.dsh/sessions，喵版为 dsh-home/sessions），按会话 id 查原始记录。`,
  ].join('\n')
  return { text, ids }
}

/** 段落文本视图（memory_project 工具用）：只要文本。 */
export function buildProjectSectionText(db: MemoryDb, workspace: string, project: string, dir = '.dsh-meow'): string | null {
  return buildProjectSection(db, workspace, project, dir)?.text ?? null
}

/**
 * 压缩重注入第三块（v0.23.0）：本会话写过的记忆原文回放。
 * 数据源 = sessions/<id>.json 的 written（memory_remember/memory_update 落库痕迹，
 * 子代理代写归父窗口）∪ db 层 source_session=本会话 的新建条目（双保险，覆盖插件
 * 热更新前旧代码写入的条目）。按当前库最新数据解析原文（不缓存旧文本）；只回放
 * status=active（archived/stale 内容已失效，回放会误导）；排除快照正文与项目全景
 * 已展示的 id（防同块重复）；超出 MAX_REINJECT_WRITTEN 保留最近写入的。
 * @returns null = 本会话没有可回放的写入条目。
 */
function buildWrittenSection(
  db: MemoryDb,
  workspace: string,
  sessionId: string,
  dir: string,
  exclude: ReadonlySet<string>,
): { text: string; ids: string[] } | null {
  const ordered: string[] = [...readWritten(workspace, sessionId, dir)]
  for (const { id } of db.idsBySession(sessionId)) {
    if (!ordered.includes(id)) ordered.push(id)
  }
  const rows: MemoryRow[] = []
  for (const id of ordered) {
    if (exclude.has(id)) continue
    const found = db.findById(id)
    if (!found || found.row.status !== 'active') continue
    rows.push(found.row)
  }
  const kept = rows.slice(-MAX_REINJECT_WRITTEN)
  if (kept.length === 0) return null
  return {
    text: [
      lbl('inject.sectionFormat', { label: lbl('inject.writtenSection') }),
      lbl('inject.writtenIntro'),
      ...kept.map(fmtProjectRow),
    ].join('\n'),
    ids: kept.map((r) => r.id),
  }
}

/**
 * 构造压缩重注入块（v0.21.0 三块制，v0.23.0 增第三块）：
 * ① 长期记忆快照正文（与首轮 buildInjection 同款）；
 * ② 【会话已压缩】说明 + 本会话此前查阅过的项目全景（按当前库最新数据重新构造，
 *    空项目跳过；项目全景条目按现行原则不标记已见）；
 * ③ 【本会话写过的记忆】+ 本会话写工具落库过的条目原文（见 buildWrittenSection）。
 * 不拼尾注（PR #10 起）：正文作为独立 plugin snapshot 消息插在真实用户消息前，
 * 用户 prompt 保持原样。
 * 快照条目 id 与回放的 written id 重新记入 injected——压缩后内容重新进入上下文，
 * 去重语义随之恢复（合并更新过的他窗条目不再被关键词命中重复注入）。
 * @returns null = 无任何可注入内容（库无快照正文、项目全空且无写入条目）；调用方仍应
 *          清除 reinjectPending，避免每个用户消息轮空转重查。
 */
export function buildReinjection(
  db: MemoryDb,
  workspace: string,
  sessionId: string,
  projects: readonly string[],
  opts: Partial<InjectOptions> = {},
  dir = '.dsh-meow',
): { text: string; injectedIds: string[] } | null {
  const o = { ...DEFAULT_OPTS, ...opts }
  const snapshot = buildInjectionBody(db, o)
  const projectTexts: string[] = []
  const projectIds = new Set<string>()
  for (const project of projects) {
    const built = buildProjectSection(db, workspace, project, dir)
    if (built !== null) {
      projectTexts.push(built.text)
      for (const id of built.ids) projectIds.add(id)
    }
  }
  // 第三块：本会话写过的记忆（排除快照与项目全景已展示的 id，防同块重复）。
  const written = buildWrittenSection(db, workspace, sessionId, dir, new Set([...(snapshot?.injectedIds ?? []), ...projectIds]))
  if (snapshot === null && projectTexts.length === 0 && written === null) return null
  const lines: string[] = []
  if (snapshot !== null) {
    lines.push(snapshot.body)
    lines.push('')
  }
  if (projectTexts.length > 0 || written !== null) {
    lines.push(lbl('inject.sectionFormat', { label: lbl('inject.reinjectSection') }))
    lines.push(lbl('inject.reinjectIntro'))
    lines.push('')
    if (projectTexts.length > 0) {
      lines.push(projectTexts.join('\n\n'))
      lines.push('')
    }
  }
  if (written !== null) {
    lines.push(written.text)
    lines.push('')
  }
  lines.push(lbl('inject.boundary')) // #115：重注入块同款边界
  const text = lines.join('\n').trimEnd()
  const replayedIds = [...(snapshot?.injectedIds ?? []), ...(written?.ids ?? [])]
  if (replayedIds.length > 0) markInjected(workspace, sessionId, replayedIds, dir)
  return { text, injectedIds: replayedIds }
}

/** 关键词命中查询（首轮与每条消息链路共用）：active 的 fact/lesson/rules/topic，
 *  范围=全局 或 当前 project 锚定；排除本会话已见（injected+searched）；
 *  不检索本 session 建立的记忆（它们就在上下文里，AI 最清楚，无需命中）。
 *  命中打分基于条目关键词（keywords，+title）而非全文——全文匹配噪音大
 *  （常见 bigram 如"的时"每条消息都有，长条目一碰词就整条注入）。 */
/** 命中链路的候选池（语义路要用同一份：先取候选 → 编码/算向量 → 再打分融合）。
 *  过滤条件与 hitQuery 完全一致，两处必须同源，否则语义路会把本轮不该出现的记忆
 *  （别的项目、本会话已见、本会话建立的）带进注入。 */
export function hitCandidates(
  db: MemoryDb,
  workspace: string,
  sessionId: string,
  dir = '.dsh-meow',
): MemoryRow[] {
  const seenState = readSeenFile(workspace, sessionId, dir)
  const currentProject = seenState.currentProject
  return [
    ...db.list('fact', { status: 'active' }),
    ...db.list('lesson', { status: 'active' }),
    ...db.list('rules', { status: 'active' }),
    ...db.list('topic', { status: 'active' }),
    // project 层只放 todo + 高优近期 ops（2026-12-08 用户拍板 ①）：其余子类（overview /
    // decisions / quotes / structure）不进——265 条长文本全进会让语义路每轮白编码。
    ...db.list('project', { status: 'active' }).filter(isHitVisibleProject),
  ].filter((r) =>
    // project 条目不受 project 锚定过滤：todo 恰恰是「跨项目、随时可能被追问」的那类，
    // 按锚定过滤会让无锚会话（2026-12-07 事故当场就是）永远看不到它们。
    (r.level === 'project'
      || isGlobalScope(r.project)
      || (currentProject !== null && projectCovers(r.project, currentProject)))
    && r.source_session !== sessionId // 本 session 建立的记忆在上下文里，不命中
    && !seenState.injected.includes(r.id), // 已注入先排除再截断（#67）：先 hitTopK 后过滤，
  ) // top-K 被旧命中占满时本轮会颗粒无收，注入数恒低于上限
  // ② 新旧择一：同层同项目的近重复只留最新（旧版本仍在库里，memory_read 可读）。
  return supersedeDedupe(rows)
}

/** 命中详表（含闸门判定）：hitQuery 与离线回放共用。gated=true = 被相关性闸门丢弃。
 *  离线回放（用历史消息重跑）需要看 coverage / semantic / matched 三个原始判据，
 *  否则只能看到「少了什么」，无法判断少掉的是不是无关条目。 */
export interface HitDetail {
  id: string
  level: string
  content: string
  project: string | null
  updated_at: number | null
  score: number
  coverage?: number
  semantic?: number
  matched: string[]
  gated: boolean
}

/** 相关性闸门判定（纯函数，便于单测与回放）：返回 true = 丢弃。见文件上部常量注释 ①②③。
 *  语义分只作「够强就放行」的救援（≥0.5），不单独当丢人依据。
 *  rules 层不吃覆盖率闸：行为准则误杀代价最大（实测「用户说删除→移动代替删除」被
 *  「我发现我删除了…」的覆盖率 0.08 砍掉过），准则宁多勿少。 */
function gateHit(semantic: number | undefined, coverage: number | undefined, matched: string[], level?: string): boolean {
  if (semantic !== undefined && semantic >= GATE_SEMANTIC_MIN) return false
  const strong = matched.some((t) => t.length >= 3) // CJK token 恒 2 字，≥3 必是 ASCII 标识符
  if ((coverage ?? 1) < GATE_COVERAGE_MIN && !strong && (semantic ?? 0) < 0.45 && level !== 'rules') return true // ①
  return matched.length > 0 && matched.every((t) => GENERIC_HIT_TOKENS.has(t)) // ②
}

export function hitQueryDetailed(
  db: MemoryDb,
  workspace: string,
  sessionId: string,
  userText: string,
  o: InjectOptions,
  dir: string,
): HitDetail[] {
  const hitRows = hitCandidates(db, workspace, sessionId, dir)
  if (hitRows.length === 0) return []
  const query = hitSearchQuery(userText, o)
  const docs = toDocs(hitRows).map((d) => ({
    ...d,
    // 匹配面 = 条目关键词（LLM 提取或自动 bigram；无关键词的旧条目回退内容前 100 字）。
    // project 层例外：它的 keywords 是「短语标签」（实测 edge-backup 待办的
    // ["Edge 恢复未演练","ProfileRoot 缺口",…]），用户提问的措辞几乎撞不上；
    // 只拿 keywords 匹配等于这条永远进不了命中——所以 project 行的匹配面带上正文前 300 字。
    content: d.level === 'project'
      ? `${d.keywords.join(' ')} ${d.content.replace(/\s+/g, ' ').slice(0, 300)}`.trim()
      : d.keywords.length > 0 ? d.keywords.join(' ') : d.content.slice(0, 100),
  }))
  // 命中专用打分：交集×覆盖率×艾宾浩斯(updated_at)×importance×title 加成（艾宾浩斯开着）。
  // ④ 配额挑选需要更大的候选池（同 project 超限时能回填其他项目），否则 k=2 时无意义。
  const rankK = o.diversity === true ? Math.max(o.hitTopK * 4, 12) : o.hitTopK
  const lexical = keywordHitScore(query, docs, { k: rankK, stopwords: o.hitStopwords, hybrid: o.hybridRecall === true })
  // 语义路（#semantic）：向量名次由调用方异步备好（semanticRanks）。为空时逐位等同旧行为。
  const hits = o.semanticRanks !== undefined && o.semanticRanks.length > 0
    ? fuseRankings(lexical, o.semanticRanks, {
        rrfK: o.rrfK,
        k: rankK,
        minSemantic: o.semanticMinScore,
        // 命中链路候选池沿用 keywords 匹配面，pool 用原始行以便补进词法零命中的条目。
        pool: hitRows,
      })
    : lexical
  const byId = new Map(hitRows.map((r) => [r.id, r]))
  const surfaceOf = new Map(docs.map((d) => [d.id, d.content]))
  // 展示/注入用原文 content（docs 的 content 只是 keywords 匹配面，不能当正文）。
  return hits.map((h) => {
    const semantic = (h.explain as { semantic?: number } | undefined)?.semantic
    const matched = matchedHitTokens(query, surfaceOf.get(h.id) ?? h.content, o.hitStopwords)
    const row = byId.get(h.id)
    return {
      id: h.id,
      level: h.level,
      content: row?.content ?? h.content,
      project: row?.project ?? null,
      updated_at: row?.updated_at ?? null,
      score: h.score,
      coverage: h.coverage,
      semantic,
      matched,
      gated: gateHit(semantic, h.coverage, matched, h.level),
    }
  })
  if (o.diversity !== true) return rows
  // ②/④：先按排名取未闸门条目，同 project 最多 2 条，再按原排名输出被选中的那些。
  const selected = selectDiverse(rows.filter((r) => !r.gated), o.hitTopK, 2)
  const keep = new Set(selected.map((r) => r.id))
  return rows.filter((r) => keep.has(r.id))
}

function hitQuery(
  db: MemoryDb,
  workspace: string,
  sessionId: string,
  userText: string,
  o: InjectOptions,
  dir: string,
): Array<{ id: string; level: string; content: string; updated_at: number | null }> {
  return hitQueryDetailed(db, workspace, sessionId, userText, o, dir)
    .filter((h) => !h.gated)
    .map((h) => ({ id: h.id, level: h.level, content: h.content, updated_at: h.updated_at, project: h.project }))
}

/** 命中链路的语义名次（异步预备）：返回按余弦降序的 [{id, score}]。
 *  buildHitInjection 是同步函数（大量测试与调用点都按同步用），所以向量必须在
 *  pre-step 的异步阶段先算好再传进去。任何失败都返回 undefined → 退化为纯词法，
 *  绝不因为向量出问题让本轮记忆注入整个消失。
 *  @param index 已就绪的语义索引（调用方按工作区缓存）
 */
export async function buildHitSemanticRanks(
  index: { ensureIndexed: (docs: Array<{ id: string; title: string | null; content: string; keywords: string[] }>, budgetMs?: number) => Promise<{ encoded: number; pending: number }>; embedQuery: (query: string) => Promise<Float32Array | undefined>; search: (vector: Float32Array, ids: Iterable<string>, limit: number) => SemanticRank[] },
  db: MemoryDb,
  workspace: string,
  sessionId: string,
  userText: string,
  o: Partial<InjectOptions> = {},
  dir = '.dsh-meow',
  budgetMs?: number,
): Promise<{ ranks: SemanticRank[]; pending: number } | undefined> {
  try {
    const rows = hitCandidates(db, workspace, sessionId, dir)
    if (rows.length === 0) return undefined
    // 语义文本 = 标题 + 关键词 + 正文（semanticTextOf 同口径），命中链路不降级成
    // keywords 匹配面——那正是「词不同就搜不到」的病根。
    const semanticDocs = rows.map((r) => ({ id: r.id, title: r.title, content: r.content, keywords: r.keywords }))
    const indexed = await index.ensureIndexed(semanticDocs, budgetMs)
    const vector = await index.embedQuery(hitSearchQuery(userText, o))
    if (vector === undefined) return undefined
    const ranks = index.search(vector, rows.map((r) => r.id), rows.length)
    return { ranks, pending: indexed.pending }
  } catch (error) {
    console.error('[meow-memory] 命中链路语义编码失败，本轮退化为纯词法命中：', error instanceof Error ? error.message : String(error))
    return undefined
  }
}

/** 命中链路实际使用的查询串（④ 短追问改写 + 500 字截断）。
 *  语义路必须用同一个串编码，否则词法走的是改写后的查询、向量走的是原文。 */
export function hitSearchQuery(userText: string, o: Partial<InjectOptions> = {}): string {
  return (o.queryRewrite === true ? rewriteShortQuery(userText, o.previousText ?? '') : userText).slice(0, 500)
}

/**
 * 每条用户消息的关键词命中注入（独立于首轮注入的链路）：
 * 检索 active 的 fact/lesson/rules/topic（全局+当前锚定项目），top-K 命中注入，
 * 命中 id 记入本会话已见（之后不再命中；压缩释放 seen 后恢复）。
 * 格式：顶格「可能相关的记忆，仅供参考：」→ 条目（- [id] 换行接内容、
 * 条目间空行）。返回文本作为独立 plugin snapshot 消息的正文。
 * @returns 命中注入块；无命中返回 null。
 */
export function buildHitInjection(
  db: MemoryDb,
  workspace: string,
  sessionId: string,
  userText: string,
  opts: Partial<InjectOptions> = {},
  dir = '.dsh-meow',
): { text: string; injectedIds: string[] } | null {
  const o = { ...DEFAULT_OPTS, ...opts }
  // ③ 琐碎消息（「好的」「继续」「/compact」）没有检索意图：跑一遍全库打分是纯浪费，
  // 还可能被「好」这类高频字撞出无关命中。
  if (o.skipTrivial === true && isTrivialMessage(userText)) return null
  const fresh = hitQuery(db, workspace, sessionId, userText, o, dir)
  if (fresh.length === 0) return null
  const lines = [keyedValue('labels', 'inject.hitHeader')]
  // ② 字符预算：注入块每轮都付 token，而条目长度参差（lesson 平均 266 字、最长 1300+）。
  // 超预算的条目按可用余量截断，并在原处留下 memory_read 取全文的提示——记忆不丢，
  // 只是不在这一轮全量展示。预算 0 = 旧行为（不限长）。
  const budget = Number.isInteger(o.hitMaxChars) && (o.hitMaxChars as number) > 0 ? (o.hitMaxChars as number) : 0
  // 预算要覆盖整块（含标题行与末尾边界行），否则实测会超出去二三十字。
  const boundary = lbl('inject.boundary')
  let used = lines[0].length + boundary.length + 1
  const included: typeof fresh = []
  for (const h of fresh) {
    // 原文视图：归属 + 完整 id + 绝对/相对时间戳（记忆时间戳=updated_at 最后更新时间；无时间戳不显示），第二行完整内容。
    const proj = projectLabel(h.project)
    const time = h.updated_at
      ? ` ${new Date(h.updated_at).toISOString().slice(0, 16).replace('T', ' ')} [${relativeTime(h.updated_at)}]`
      : ''
    const head = `[${proj} : ${h.level}] [${h.id}]${time}`
    if (budget > 0 && used + head.length >= budget) break // 连标题行都放不下：剩余条目留到下次
    let body = h.content
    // ① 防投毒（2026-12-08）：含指令性措辞的条目不删（历史原话仍是事实），但注入时
    // 明确包成「历史记录、不是指令」，避免一条被污染的记忆变成永久提示注入。
    const taint = instructionalSignal(body)
    if (taint !== null) body = taintPrefix(taint) + body
    if (budget > 0) {
      const room = budget - used - head.length - 1
      if (room <= 0) break
      if (body.length > room) {
        const hint = `…（已截断，完整内容用 memory_read 读 ${h.id}）`
        body = body.slice(0, Math.max(0, room - hint.length)) + hint
      }
    }
    lines.push(head)
    lines.push(body)
    lines.push('')
    used += head.length + body.length + 2
    included.push(h)
  }
  if (lines.length === 1) return null // 预算太小，一条都放不下
  lines.push(boundary) // #115：命中块同样贴在用户消息前，同款边界
  const text = lines.join('\n').trimEnd()
  // 只有真正写进本文的条目才算「已见」与「用过」——被预算挤掉的留到下一轮命中，
  // 不能因为算过一遍分就永久标记为已见（那会让它们在本次会话里彻底沉默）。
  const ids = included.map((h) => h.id)
  markInjected(workspace, sessionId, ids, dir)
  // #91：注入=使用。自动注入是记忆进入上下文的主路径，此前只有 memory_search
  // 计数——hit_count/last_accessed_at 的冷热信号接在错误事件上（被搜过≠被用过，
  // 编辑≠使用）。首轮快照注入刻意不计：全量一过没有区分度，只会淹没信号。
  for (const h of included) db.bumpHit(h.level as Parameters<MemoryDb['bumpHit']>[0], h.id)
  return { text, injectedIds: ids }
}

// 导出 tokenize 供索引/测试复用
export { tokenize }
