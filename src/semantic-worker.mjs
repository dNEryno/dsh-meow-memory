/**
 * 语义向量 worker（child_process.fork 出来的子进程，ELECTRON_RUN_AS_NODE=1）。
 *
 * 为什么单独进程：@huggingface/transformers + onnxruntime-node 是原生模块，
 * 加载后常驻数百兆原生内存；放进宿主进程会拖慢首 token、崩了会带崩 DSH。
 * 本文件不参与 esbuild 打包，由 build.mjs 原样拷到 lib/ 下。
 *
 * IPC 通道：这里是 fork 出来的**子进程**，只能用 process.send / process.on('message')；
 * worker_threads 的 parentPort 在这里恒为 null（第一版用错，导致子进程起来就静默退出）。
 *
 * 协议（serialization=advanced）：
 *   请求 { id, op: 'embed', texts: string[], modelDir, pooling }
 *        { id, op: 'probe', modelDir, pooling }  → 只加载模型、回 ready
 *        { id, op: 'shutdown' }
 *   响应 { id, ok: true, vectors?: Float32Array[], dim?: number, ms?: number }
 *        { id, ok: false, error: string }
 */

let pipelinePromise = null
let modelKey = ''

async function loadPipeline(modelDir, pooling) {
  const key = `${modelDir}|${pooling}`
  if (pipelinePromise !== null && modelKey === key) return pipelinePromise
  modelKey = key
  const { pipeline } = await import('@huggingface/transformers')
  pipelinePromise = pipeline('feature-extraction', modelDir, { dtype: 'q8' })
  return pipelinePromise
}

async function embed(modelDir, pooling, texts) {
  const started = Date.now()
  const pipe = await loadPipeline(modelDir, pooling)
  const out = []
  // 逐条编码：短文本批量收益有限，逐条可把单条失败隔离开（一条坏文本不拖垮整批）。
  for (const text of texts) {
    const tensor = await pipe(text, { pooling, normalize: true })
    const data = tensor.data
    out.push(data instanceof Float32Array ? data : new Float32Array(data))
    tensor.dispose?.()
  }
  return { vectors: out, dim: out.length > 0 ? out[0].length : 0, ms: Date.now() - started }
}

function send(message) {
  if (typeof process.send === 'function') process.send(message)
}

process.on('message', async (message) => {
  if (message === null || typeof message !== 'object') return
  const { id, op } = message
  if (typeof id !== 'number') return
  try {
    if (op === 'shutdown') {
      send({ id, ok: true })
      setTimeout(() => process.exit(0), 10)
      return
    }
    if (op === 'probe') {
      const started = Date.now()
      await loadPipeline(message.modelDir, message.pooling ?? 'cls')
      send({ id, ok: true, ms: Date.now() - started })
      return
    }
    if (op === 'embed') {
      const result = await embed(message.modelDir, message.pooling ?? 'cls', message.texts ?? [])
      send({ id, ok: true, ...result })
      return
    }
    send({ id, ok: false, error: `unknown op: ${String(op)}` })
  } catch (error) {
    send({ id, ok: false, error: error instanceof Error ? error.message : String(error) })
  }
})
