/**
 * meow-memory — 出厂默认值的单一来源（纯数据模块，host 与 client 共用）。
 *
 * 两个消费者：
 *  ①host：config 解析兜底 + 设置页 base（预填层）的默认部分（index.ts）；
 *  ②client：设置页「恢复默认」按钮的写入目标 + 「已覆盖」徽章的判定基准（settings-page.ts）。
 *
 * 为什么要共用：设置页原来的「恢复默认」只做"删掉 user 层字段、显示回落 base"，
 * 而 base = 出厂默认 + patch 基线（cordis.patch.yml），于是 patch 里手编的非默认值
 * 会被当成"默认"还给用户——2026-09-10 猫猫实证踩到（3080 patch 写死的
 * zai-coding-cn/glm-5.3-flash 成了「反思/梦境换模型」的恢复默认结果）。
 * 现在语义统一为：**恢复默认 = 回到插件出厂默认**。
 *
 * 约束：本文件不得 import 任何 host 依赖（node/DB/prompts/React）——它会被打进
 * client bundle。
 */

/** rulesReviewDays 的单一默认来源：zod schema / resolveConfig 兜底 / 各运行时函数默认参数
 *  统一引用此处（dream.ts re-export）——改默认值只动这一行。 */
export const DEFAULT_RULES_REVIEW_DAYS = 2

/** 出厂默认值（设置页 base 的默认层）。promptLang 刻意缺席=未设置语义（默认 zh+首用引导）。 */
export const CONFIG_DEFAULTS = {
  enabled: true,
  projectDir: '.dsh-meow',
  hitTopK: 2,
  /** #122：命中链路停用词扩展（领域流程词）。设置页暂无列表编辑器，经 cordis.patch.yml 配置。 */
  hitStopwords: [],
  titleMax: 40,
  /** 首轮画像条数上限（soul+user 合并池按 importance→新近度截 top N；0=全量）。 */
  profileMax: 0,
  reflect: true,
  /** #127：上下文压缩落地后是否重新注入记忆块（默认开）。关闭 = 第三方高频压缩插件
   *  的止损旋钮；代价是官方大压缩压掉记忆块后也不再补（设置页 hint 写明）。 */
  reinject: true,
  reflectTurns: 7,
  /** 混合召回（默认关）：开启后 memory_search / 命中链路 / 自动注入都走「字面 BM25 +
   *  PRF 近邻 + 使用热度」三路 RRF 融合，并把分档衰减换成连续半衰期曲线。
   *  关掉＝旧行为逐位不变，出问题只关这一个开关即回退。 */
  hybridRecall: false,
  /** 混合召回的 RRF 常数：score = Σ 1/(rrfK + 名次)。60 为信息检索惯用值。 */
  rrfK: 60,
  /** 语义召回（默认关）：把查询与记忆都编码成稠密向量，余弦排名后与词法名次做
   *  RRF 融合——解决「意思一样、用词完全不同」搜不到的问题。开启后首次检索会在
   *  后台分批给全库补编码（每条 512 维），完成后常驻内存。 */
  semanticRecall: false,
  /** 语义召回用的本地模型（须已下载到 dsh-knowledge 的模型缓存目录）。 */
  semanticModel: 'Xenova/bge-small-zh-v1.5',
  /** 语义路最低余弦分（绝对底线，配合「相对本轮最高分」双闸）：低于此值不参与名次
   *  融合。bge-small-zh 在中文短文本上的底噪很高（实测无关条目中位数 0.33~0.43），
   *  所以真正的闸门是相对门槛，这个值只是防呆。 */
  semanticMinScore: 0.45,
  /** 交叉编码精排（默认开）：语义召回/词法融合出前 N 条后，用 bge-reranker-base
   *  把「问题 × 候选」成对喂进模型逐条打分重排。余弦只看整体方向像不像，精排才判
   *  「这条到底有没有回答问题」——实测前 3 名分差从 0.009~0.119 提到 0.107~0.585。
   *  只用在用户主动 memory_search；每轮自动注入不开（那里多等 1 秒不值）。 */
  rerankRecall: true,
  /** 精排模型（须已在 dsh-knowledge 模型缓存目录下）。 */
  rerankModel: 'Xenova/bge-reranker-base',
  /** 精排只看融合后的前 N 条：再往下排的条目本来也不会进结果，白花时间。 */
  rerankTopN: 8,
  /** 「这条确实相关」的置信门槛：低于它的候选不删除，只排到置信候选之后。 */
  rerankMinScore: 0.5,
  /** 写入侧判重的精排门槛：双向打分取较小值 ≥ 它就认为「库里已有同一件事」，改为更新
   *  那条而不是新增。实测真重复对中位 0.998、无关对中位 0.015，0.6 落在两者之间。 */
  dedupRerankScore: 0.6,
  /** 命中注入块的正文字符预算（0=不限长）。命中条目长度参差（lesson 平均 266 字、
   *  最长 1300+），hitTopK=2 时理论上每轮能塞进 2600 字，全是重复付费的输入 token。
   *  超预算的条目截断并留 memory_read 取全文的提示：记忆不丢，只是不在本轮全量展开。 */
  hitMaxChars: 1200,
  /** 琐碎消息跳过命中链路（默认开）：「好的」「继续」「嗯」这类确认/寒暄与斜杠命令
   *  没有检索意图，跑一遍全库打分纯浪费，还可能被高频字撞出无关命中。 */
  skipTrivial: true,
  /** 短追问查询改写（默认开）：「那第二个呢」「这个再改改」这类脱离上文的指代句，
   *  检索时拼上本会话最后一条真实用户消息，否则词面/语义信号都不够、命中率接近 0。 */
  queryRewrite: true,
  autoMigrate: true,
  /** 全局目录选择：''=默认（平台用户主目录）；预设标记或绝对路径见 home-dir.ts。
   *  恢复默认写入 ''（而非删字段）=回落平台默认目录。 */
  homeDir: '',
  dream: {
    enabled: true,
    idleMinutes: 180,
    suppressWindows: [{ start: '09:00', end: '12:00' }, { start: '14:00', end: '18:00' }],
    suppressLeadMinutes: 15,
    checkMinutes: 15,
    timeZone: 'Asia/Shanghai',
    rulesReviewDays: DEFAULT_RULES_REVIEW_DAYS,
  },
  delegate: { model: '', effort: '' },
  /** 记忆库自动备份（#37 增量②，默认关）：开启后每次 dream 收尾把 memory.db
   *  快照轮转到 memory.db.bak（VACUUM INTO 一致性备份）。 */
  backup: { enabled: false },
  /** 工作区停用名单（#28）：列出的工作区（cwd 归一匹配）完全停用记忆——读/整理/写
   *  全部拒绝（含手动 /dream）。用于一次性任务的工作区，避免污染记忆库。 */
  disabledWorkspaces: [],
  /** 隐私倾向（默认关=记忆如实记录）：开启后 memory_remember / memory_update 的
   *  工具描述追加「不记录敏感信息」红线句（prompt 级约束，非写入闸门）。 */
  privacy: { enabled: false },
}

/** 字段形状（settings-page 的 FieldSpec 子集：sub 缺省=顶层标量，给定=dream/delegate 子键）。 */
export interface DefaultFieldSpec {
  key: string
  sub?: string
}

/**
 * 读某字段的出厂默认值：不在默认表里的字段（如 promptLang）返回 undefined
 * ——调用方据此区分"有出厂默认"与"语义=未设置"两条分支。
 */
export function factoryDefaultOf(spec: DefaultFieldSpec): unknown {
  const scope: unknown = spec.sub === undefined
    ? CONFIG_DEFAULTS as unknown
    : (CONFIG_DEFAULTS as unknown as Record<string, unknown>)[spec.sub]
  if (scope === undefined || scope === null || typeof scope !== 'object') return undefined
  return (scope as Record<string, unknown>)[spec.key]
}
