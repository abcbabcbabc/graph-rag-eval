import { useMemo, useState } from 'react'
import { Alert, Badge, Button, Card, Empty, Input, Layout, List, Tag, Tooltip, Typography, message } from 'antd'
import { ArrowUpOutlined, FileTextOutlined, LockOutlined, RadarChartOutlined, SafetyCertificateOutlined } from '@ant-design/icons'
import { streamResearch, type Citation, type Document } from './api'

const { Header, Content, Sider } = Layout
const { Text, Title, Paragraph } = Typography

export type AnswerSegment =
  | { kind: 'text'; value: string }
  | { kind: 'citation'; chunkId: string }

export function parseAnswer(answer: string): AnswerSegment[] {
  const segments: AnswerSegment[] = []
  const citationPattern = /\[\[([^\[\]\n]+)\]\]/g
  let cursor = 0
  let match: RegExpExecArray | null
  while ((match = citationPattern.exec(answer)) !== null) {
    if (match.index > cursor) segments.push({ kind: 'text', value: answer.slice(cursor, match.index) })
    segments.push({ kind: 'citation', chunkId: match[1] })
    cursor = match.index + match[0].length
  }
  if (cursor < answer.length) segments.push({ kind: 'text', value: answer.slice(cursor) })
  return segments
}

function hideOpenCitation(answer: string): string {
  const opening = answer.lastIndexOf('[[')
  if (opening < 0 || answer.indexOf(']]', opening + 2) >= 0) return answer
  return answer.slice(0, opening)
}

interface Turn { question: string; answer: string; citations: Citation[]; documents: Document[]; requestId?: string; tokenUsed?: number; valid: boolean }
interface CitationTextProps { answer: string; citations: Citation[]; documents: Document[]; streaming: boolean }

function CitationText({ answer, citations, documents, streaming }: CitationTextProps) {
  const byChunk = new Map(citations.map((citation) => [citation.chunk_id, citation]))
  const evidenceByChunk = new Map(documents.map((document) => [document.chunk_id, document]))
  const numbers = new Map<string, number>()
  let nextNumber = 1
  return <>{parseAnswer(hideOpenCitation(answer)).map((segment, index) => {
    if (segment.kind === 'text') return <span key={`text-${index}`}>{segment.value}</span>
    if (streaming) return null
    const citation = byChunk.get(segment.chunkId)
    if (!citation) return <sup className="citation-chip citation-chip-unknown" key={`unknown-${index}`}>[?]</sup>
    const evidence = evidenceByChunk.get(segment.chunkId)
    if (!numbers.has(segment.chunkId)) numbers.set(segment.chunkId, nextNumber++)
    const number = numbers.get(segment.chunkId) as number
    const source = evidence?.source ?? citation.source
    const sourceName = source.split(/[\\/]/).pop() ?? source
    return <Tooltip key={`citation-${segment.chunkId}-${index}`} title={<div className="citation-popover"><b>{sourceName}</b><span>{(evidence?.text ?? citation.claim).slice(0, 200)}</span><small>{segment.chunkId}</small></div>}><sup className="citation-chip">{number}</sup></Tooltip>
  })}</>
}

function citationNumberMap(answer: string, citations: Citation[]): Map<string, number> {
  const allowed = new Set(citations.map((citation) => citation.chunk_id))
  const numbers = new Map<string, number>()
  let nextNumber = 1
  for (const segment of parseAnswer(answer)) {
    if (segment.kind === 'citation' && allowed.has(segment.chunkId) && !numbers.has(segment.chunkId)) numbers.set(segment.chunkId, nextNumber++)
  }
  return numbers
}

export function App() {
  const [question, setQuestion] = useState('')
  const [turns, setTurns] = useState<Turn[]>([])
  const [draft, setDraft] = useState('')
  const [activeAnswer, setActiveAnswer] = useState('')
  const [citations, setCitations] = useState<Citation[]>([])
  const [documents, setDocuments] = useState<Document[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string>()
  const activeEvidence = useMemo(() => documents.length ? documents : citations.map((citation) => ({ chunk_id: citation.chunk_id, text: citation.claim, source: citation.source, score: 0 })), [documents, citations])

  async function submit() {
    const nextQuestion = question.trim()
    if (!nextQuestion || loading) return
    setQuestion(''); setDraft(''); setActiveAnswer(''); setCitations([]); setDocuments([]); setError(undefined); setLoading(true)
    try {
      await streamResearch(nextQuestion, (event) => {
        if (event.type === 'token') setDraft((current) => current + event.content)
        else {
          setDraft(''); setActiveAnswer(event.answer); setCitations(event.citations); setDocuments(event.documents ?? [])
          setTurns((current) => [...current, { question: nextQuestion, answer: event.answer, citations: event.citations, documents: event.documents ?? [], requestId: event.request_id, tokenUsed: event.token_used, valid: true }])
        }
      })
    } catch (caught) { const text = caught instanceof Error ? caught.message : '请求失败'; setError(text); message.error(text) }
    finally { setLoading(false) }
  }

  const panelAnswer = draft || activeAnswer
  const panelNumbers = citationNumberMap(panelAnswer, citations)
  const orderedEvidence = panelNumbers.size === 0 ? activeEvidence : [...activeEvidence].sort((left, right) => (panelNumbers.get(left.chunk_id) ?? Number.MAX_SAFE_INTEGER) - (panelNumbers.get(right.chunk_id) ?? Number.MAX_SAFE_INTEGER))
  return <Layout className="app-shell"><Header className="topbar"><div className="brand"><div className="brand-mark"><RadarChartOutlined /></div><div><Text className="eyebrow">VERITASRAG</Text><Title level={4}>Research Console</Title></div></div><div className="top-status"><Badge status="processing" text="本地推理服务" /><span className="divider" /><LockOutlined /> 端到端引用校验</div></Header><Layout className="workspace"><Content className="chat-column"><div className="conversation-head"><div><Text className="eyebrow">多智能体研究助手</Text><Title level={2}>从问题到可验证答案</Title><Paragraph>检索、写作与 Critic 校验在一条流中完成。</Paragraph></div><Tag icon={<SafetyCertificateOutlined />} color="green">仅展示已验证引用</Tag></div><div className="conversation">{turns.length === 0 && !draft && <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="输入一个关于 AI Agent 的问题开始研究" className="empty-state" />}{turns.map((turn, index) => <div className="turn" key={`${turn.requestId ?? index}`}><div className="question-bubble">{turn.question}</div><Card className="answer-card" bordered={false}><div className="answer-label"><span><SafetyCertificateOutlined /> VERIFIED ANSWER</span><small>{turn.tokenUsed ? `${turn.tokenUsed} tokens` : ''}</small></div><Paragraph className="answer-text"><CitationText answer={turn.answer} citations={turn.citations} documents={turn.documents} streaming={false} /></Paragraph></Card></div>)}{draft && <Card className="answer-card streaming" bordered={false}><div className="answer-label"><span><Badge status="processing" /> LIVE DRAFT</span></div><Paragraph className="answer-text"><CitationText answer={draft} citations={citations} documents={activeEvidence} streaming={true} /><span className="cursor" /></Paragraph></Card>}{error && <Alert type="error" showIcon message="引用校验未通过" description={error.includes('422') ? '草稿引用校验失败，已阻断。请修改问题后重试。' : error} className="error-alert" />}</div><div className="composer"><Input.TextArea value={question} onChange={(event) => setQuestion(event.target.value)} onPressEnter={(event) => { if (!event.shiftKey) { event.preventDefault(); void submit() } }} placeholder="询问 AI Agent、RAG 或多智能体系统…" autoSize={{ minRows: 1, maxRows: 4 }} disabled={loading} /><Button type="primary" shape="circle" icon={<ArrowUpOutlined />} onClick={() => void submit()} loading={loading} disabled={!question.trim()} /></div><Text className="composer-hint">Enter 发送 · Shift + Enter 换行</Text></Content><Sider width={340} className="evidence-sider"><div className="evidence-head"><div><Text className="eyebrow">EVIDENCE DECK</Text><Title level={4}>检索证据</Title></div><Tag>{activeEvidence.length} chunks</Tag></div>{activeEvidence.length === 0 ? <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="发送问题后显示证据" /> : <List dataSource={orderedEvidence} renderItem={(document) => { const number = panelNumbers.get(document.chunk_id); return <List.Item className="evidence-item"><div className="evidence-index">{number ? `${number}.` : '—'}</div><Text className="evidence-text" ellipsis={{ tooltip: document.text }}>{document.text}</Text><div className="evidence-meta"><FileTextOutlined /> {document.source} {document.score > 0 && <span>{document.score.toFixed(2)}</span>}</div></List.Item> }} />}</Sider></Layout></Layout>
}
