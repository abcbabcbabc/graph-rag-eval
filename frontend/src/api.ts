export interface ResearchRequest { question: string }
export interface Document { chunk_id: string; text: string; source: string; score: number }
export interface Citation { chunk_id: string; claim: string; source: string }
export interface CompleteEvent {
  type: 'complete'; request_id: string; answer: string; citations: Citation[]; token_used: number; documents?: Document[]
}
export interface TokenEvent { type: 'token'; content: string }
export type ResearchEvent = TokenEvent | CompleteEvent

export async function streamResearch(question: string, onEvent: (event: ResearchEvent) => void): Promise<void> {
  const response = await fetch('/api/research', {
    method: 'POST', headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify({ question } satisfies ResearchRequest),
  })
  if (!response.ok) {
    let detail = '研究请求失败，请稍后重试'
    try { const payload = (await response.json()) as { detail?: string }; detail = payload.detail ?? detail } catch { /* non-JSON error */ }
    throw new Error(`${response.status} · ${detail}`)
  }
  if (!response.body) throw new Error('服务未返回可读取的 SSE 流')
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  while (true) {
    const { value, done } = await reader.read()
    buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done })
    const events = buffer.split('\n\n')
    buffer = events.pop() ?? ''
    for (const raw of events) {
      const line = raw.split('\n').find((entry) => entry.startsWith('data:'))
      if (!line) continue
      onEvent(JSON.parse(line.slice(5).trim()) as ResearchEvent)
    }
    if (done) break
  }
}
