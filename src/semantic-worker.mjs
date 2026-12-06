/**
 * 语义向量 / 精排 worker（child_process.fork 出来的子进程，ELECTRON_RUN_AS_NODE=1）。
 *
 * 为什么单独进程：@huggingface/transformers + onnxruntime-node 是原生模块，
 * 加载后常驻数百兆到一两 G 原生内存；放进宿主进程会拖慢首 token、崩了会带崩 DSH。
 * 本文件不参与 esbuild 打包，由 build.mjs 原样拷到 lib/ 下。
 *
 * IPC 通道：这里是 fork 出来的**子进程**，只能用 process.send / process.on('message')；
 * worker_threads 的 parentPort 在这里恒为 null（第一版用错，导致子进程起来就静默退出）。
 *
 * 协议（serialization=advanced）：
 *   请求 { id, op: 'embed', texts: string[], modelDir, pooling }
 *        { id, op: 'probe', modelDir, pooling }  → 只加载 embedding 模型、回 ready
 *        { id, op: 'rerank', pairs: [{query, passage}], modelDir, batch? }
 *        { id, op: 'shutdown' }
 *   响应 { id, ok: true, vectors?: Float32Array[], dim?: number, scores?: number[], ms?: number }
 *        { id, ok: false, error: string }
 *
 * 两种模型各占一个 pipeline 槽位：embedding（bge-small-zh，约 0.4G）与 reranker
 * （bge-reranker-base，约 0.3G）。按 key 缓存，不会互相顶掉。
 */

const pipelines = new Map()
const rerankers = new Map()

async function loadPipeline(modelDir, pooling) {
  const key = `${modelDir}|${pooling}`
  if (pipelines.has(key)) return pipelines.get(key)
  const { pipeline } = await import('@huggingface/transformers')
  const promise = pipeline('feature-extraction', modelDir, { dtype: 'q8' })
  pipelines.set(key, promise)
  return promise
}

async function loadReranker(modelDir) {
  const key = String(modelDir)
  if (rerankers.has(key)) return rerankers.get(key)
  const tf = await import('@huggingface/transformers')
  const promise = (async () => {
    const tokenizer = await tf.AutoTokenizer.from_pretrained(modelDir)
    const model = await tf.AutoModelForSequenceClassification.from_pretrained(modelDir, { dtype: 'q8' })
    return { tokenizer, model }
  })()
  rerankers.set(key, promise)
  return promise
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

/**
 * 交叉编码打分：把 (问题, 候选) 成对喂进模型，输出 0~1 的相关度。
 * 这是「这条到底有没有回答问题」的判断，余弦只看整体方向像不像——两者互补。
 */
async function rerank(modelDir, pairs, batchSize) {
  const started = Date.now()
  const { tokenizer, model } = await loadReranker(modelDir)
  const size = Number.isInteger(batchSize) && batchSize > 0 ? batchSize : 8
  const scores = []
  for (let i = 0; i < pairs.length; i += size) {
    const slice = pairs.slice(i, i + size)
    const inputs = await tokenizer(slice.map((p) => String(p.query ?? '')), {
      text_pair: slice.map((p) => String(p.passage ?? '')),
      padding: true,
      truncation: true,
    })
    const out = await model(inputs)
    const logits = out.logits ?? out
    const data = logits.data
    const dims = logits.dims
    const cols = Array.isArray(dims) && dims.length > 0 ? dims[dims.length - 1] : 1
    for (let b = 0; b < slice.length; b++) {
      const raw = data[b * cols]
      scores.push(1 / (1 + Math.exp(-raw)))
    }
  }
  return { scores, ms: Date.now() - started }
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
    if (op === 'rerank') {
      const result = await rerank(message.modelDir, message.pairs ?? [], message.batch)
      send({ id, ok: true, ...result })
      return
    }
    send({ id, ok: false, error: `unknown op: ${String(op)}` })
  } catch (error) {
    send({ id, ok: false, error: error instanceof Error ? error.message : String(error) })
  }
})
