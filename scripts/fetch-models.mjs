#!/usr/bin/env node
/**
 * 下载语义召回 / 交叉精排需要的两个本地模型。
 *
 * 为什么不在仓库里放模型：两个模型合计约 401 MB（bge-small-zh-v1.5 113.8 MB +
 * bge-reranker-base 287.5 MB），塞进 git 会让每次 clone 都变慢，且 GitHub 单文件
 * 限制 100 MB、必须上 LFS。模型本身是公开权重，随时可重下。
 *
 * 用法：
 *   node scripts/fetch-models.mjs                    # 下到 DSH 默认缓存目录
 *   node scripts/fetch-models.mjs --dir D:/models    # 下到指定目录
 *   node scripts/fetch-models.mjs --source hf        # 强制走 HuggingFace 官方
 *   node scripts/fetch-models.mjs --force            # 已存在也重下
 *
 * 默认目标目录与 dsh-knowledge 共用，避免两个插件各存一份 400 MB：
 *   <DSH_HOME>/cache/dsh-knowledge/local-models/Xenova
 *
 * 只下 q8 量化版（model_quantized.onnx）：插件用 dtype:'q8' 加载，
 * 全量 fp32 版（90.5 MB / 995 MB）用不上，不下。
 *
 * 源优先级（2026-12-06 实测，同一文件 24 MB）：
 *   modelscope 约 15.6 MB/s（国内最稳，默认首选）
 *   huggingface 约 210 KB/s
 *   hf-mirror 约 68 KB/s（它会 308 跳回 huggingface 官方 CDN，实际没加速）
 * 所以镜像优先走 modelscope；失败再依次退到 huggingface、hf-mirror。
 */
import { createWriteStream } from 'node:fs'
import { mkdir, rename, stat, unlink } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { homedir } from 'node:os'
import { pipeline } from 'node:stream/promises'
import { Readable } from 'node:stream'

/** 下载源：base 拼 repo + revision + 文件相对路径。 */
const SOURCES = [
  { id: 'modelscope', base: 'https://modelscope.cn/models', revision: 'master' },
  { id: 'huggingface', base: 'https://huggingface.co', revision: 'main' },
  { id: 'hf-mirror', base: 'https://hf-mirror.com', revision: 'main' },
]

/** 模型清单：repo id + 需要的文件 + 期望字节数（用于校验完整性）。 */
const MODELS = [
  {
    repo: 'Xenova/bge-small-zh-v1.5',
    files: [
      ['config.json', 716],
      ['tokenizer.json', 439125],
      ['tokenizer_config.json', 367],
      ['onnx/model_quantized.onnx', 24010842],
    ],
  },
  {
    repo: 'Xenova/bge-reranker-base',
    files: [
      ['config.json', 782],
      ['tokenizer.json', 17098079],
      ['tokenizer_config.json', 443],
      ['special_tokens_map.json', 279],
      ['quantize_config.json', 882],
      ['sentencepiece.bpe.model', 5069051],
      ['onnx/model_quantized.onnx', 279301077],
    ],
  },
]

function parseArgs(argv) {
  const out = { dir: '', only: '', force: false }
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === '--dir') out.dir = argv[++i] ?? ''
    else if (arg === '--source') out.only = argv[++i] ?? ''
    else if (arg === '--force') out.force = true
  }
  return out
}

/**
 * 默认模型根目录。注意这里是 `local-models`，不是 `local-models/Xenova`：
 * 下面的 repo id 本身就以 `Xenova/` 开头，拼起来才是
 * `<DSH_HOME>/cache/dsh-knowledge/local-models/Xenova/bge-small-zh-v1.5`。
 * 早一版把根目录写成 `.../local-models/Xenova`，结果下到了 `Xenova/Xenova/` 里。
 */
function defaultModelDir() {
  const home = process.env.DSH_HOME || join(homedir(), '.dsh')
  return join(home, 'cache', 'dsh-knowledge', 'local-models')
}

async function sizeOf(path) {
  try {
    const info = await stat(path)
    return info.isFile() ? info.size : -1
  } catch {
    return -1
  }
}

async function download(url, target) {
  const response = await fetch(url, { redirect: 'follow' })
  if (!response.ok || response.body === null) {
    throw new Error(`HTTP ${response.status} ${response.statusText}`)
  }
  await mkdir(dirname(target), { recursive: true })
  const partial = `${target}.part`
  await pipeline(Readable.fromWeb(response.body), createWriteStream(partial))
  await rename(partial, target)
}

/** 按源优先级逐个尝试，命中即返回；全失败返回最后一次错误。 */
async function fetchWithFallback(repo, rel, target, sources) {
  let lastError
  for (const source of sources) {
    const url = `${source.base}/${repo}/resolve/${source.revision}/${rel}`
    try {
      await download(url, target)
      return source.id
    } catch (error) {
      lastError = error
      try { await unlink(`${target}.part`) } catch { /* 忽略 */ }
    }
  }
  throw lastError ?? new Error('所有下载源都失败')
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const root = args.dir === '' ? defaultModelDir() : resolve(args.dir)
  const sources = args.only === ''
    ? SOURCES
    : SOURCES.filter((s) => s.id === args.only)
  if (sources.length === 0) {
    console.error(`[fetch-models] 未知的 --source "${args.only}"，可选：${SOURCES.map((s) => s.id).join(', ')}`)
    process.exitCode = 2
    return
  }
  console.log(`[fetch-models] 目标 = ${root}`)
  console.log(`[fetch-models] 源   = ${sources.map((s) => s.id).join(' → ')}`)

  let downloaded = 0
  let skipped = 0
  let failed = 0

  for (const model of MODELS) {
    const dir = join(root, model.repo)
    console.log(`\n[fetch-models] ${model.repo}`)
    for (const [rel, expected] of model.files) {
      const target = join(dir, rel)
      const current = await sizeOf(target)
      if (!args.force && current === expected) {
        console.log(`  = ${rel}（已存在，${expected} 字节）`)
        skipped += 1
        continue
      }
      process.stdout.write(`  ↓ ${rel} ... `)
      try {
        const used = await fetchWithFallback(model.repo, rel, target, sources)
        const got = await sizeOf(target)
        if (got !== expected) {
          // 不删文件：让调用方看到大小以便判断，也避免重下时白等
          console.log(`大小不符（期望 ${expected}，实得 ${got}），源 ${used}`)
          failed += 1
          continue
        }
        console.log(`OK（${got} 字节，源 ${used}）`)
        downloaded += 1
      } catch (error) {
        console.log(`失败：${error instanceof Error ? error.message : String(error)}`)
        failed += 1
      }
    }
  }

  console.log(`\n[fetch-models] 完成：新下载 ${downloaded} 个，已存在 ${skipped} 个，失败 ${failed} 个`)
  if (failed > 0) {
    console.log('[fetch-models] 有文件失败。可选：--source modelscope / huggingface / hf-mirror 换源重试，或 --force 重下。')
    console.log('[fetch-models] 模型缺失时插件自动降级为纯词法检索，不会崩，但语义召回与精排不生效。')
    process.exitCode = 1
  }
}

// 显式退出：Node 的 fetch（undici）会保持 keep-alive 连接，事件循环不空退，
// 全部下完脚本还会挂在那里几分钟，看起来像卡死。
main()
  .catch((error) => {
    console.error('[fetch-models] 致命错误：', error)
    process.exitCode = 1
  })
  .finally(() => {
    process.exit(process.exitCode ?? 0)
  })
