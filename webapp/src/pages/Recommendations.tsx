import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, ApiError, type Recommendation } from '../api'
import { Decide } from '../components/Decide'
import { PriceBand } from '../charts/Micro'
import { BoundBadges, ChannelKey, Empty, ErrorBox, PageHead, Pager, PriceMove, ReadOnly, StatusBadge } from '../components/ui'
import { useApp } from '../context'
import { channelLabel, longDate, money, num, pct, shortDate } from '../format'
import { usePoll } from '../hooks'

export default function Recommendations({ title = 'Recommendations' }: { title?: string }) {
  const { status, version, toast, bump, canEdit } = useApp()
  const [channel, setChannel] = useState('')
  const [q, setQ] = useState('')
  const [onlyBound, setOnlyBound] = useState(false)
  const [picked, setPicked] = useState<Set<number>>(new Set())
  const [busy, setBusy] = useState(false)
  const [offset, setOffset] = useState(0)
  const [limit, setLimit] = useState(10)
  // Rows decided one at a time on this view, kept where they were (showing
  // their new status) so the row below does not slide up under the pointer
  // and catch a second click. Cleared whenever the view itself changes.
  const [held, setHeld] = useState<Map<number, { rec: Recommendation; index: number }>>(new Map())

  const currentDay = status.data?.sim?.sim_date ?? status.data?.sim_date ?? null
  const generatedDay = status.data?.last_generation?.sim_date ?? null
  const calculating = currentDay != null && generatedDay !== currentDay

  // Any filter change starts again from the first page.
  useEffect(() => { setOffset(0); setPicked(new Set()) }, [channel, q, onlyBound])
  useEffect(() => { setPicked(new Set()) }, [currentDay])
  useEffect(() => { setHeld(new Map()) }, [channel, q, onlyBound, offset, limit, status.data?.display_date])

  const recs = usePoll(() => api.recommendationsPage({
    status: 'pending',
    channel: channel || undefined, q: q.trim() || undefined, bound: onlyBound,
    limit, offset,
  }), 4000, [channel, q, onlyBound, limit, offset, version])

  // While the next day's recommendations are being generated, poll status
  // faster than the global 2 s interval so we don't miss the ready window
  // between days, then refresh the page in place without wiping recs.data.
  useEffect(() => {
    if (!calculating) return
    const id = window.setInterval(() => { if (!document.hidden) status.refresh() }, 300)
    return () => window.clearInterval(id)
  }, [calculating, status.refresh])

  useEffect(() => {
    if (currentDay != null && generatedDay === currentDay) {
      recs.refresh()
    }
  }, [currentDay, generatedDay, recs.refresh])

  const rawFetched = recs.data?.items ?? []
  const stale = currentDay != null && rawFetched.length > 0 && rawFetched.every(r => r.sim_date !== currentDay)
  const waitingForDay = calculating || stale
  const fetched = currentDay != null
    ? rawFetched.filter(r => r.sim_date === currentDay && r.status === 'pending')
    : rawFetched.filter(r => r.status === 'pending')
  const rows = (() => {
    if (waitingForDay) return []
    if (!held.size) return fetched
    const out = fetched.filter(r => !held.has(r.id))
    ;[...held.values()].sort((a, b) => a.index - b.index)
      .forEach(h => out.splice(Math.min(h.index, out.length), 0, h.rec))
    return out
  })()
  const hold = (d: Recommendation) => setHeld(m => {
    const n = new Map(m); n.set(d.id, { rec: d, index: rows.findIndex(x => x.id === d.id) }); return n
  })
  const total = recs.data?.total ?? 0
  // Deciding rows on the last page can empty it: step back rather than show nothing.
  useEffect(() => { if (recs.data && offset > 0 && offset >= total) setOffset(Math.max(0, Math.ceil(total / limit) - 1) * limit) },
    [recs.data, offset, total, limit])
  const pendingIds = canEdit ? rows.filter(r => r.status === 'pending').map(r => r.id) : []
  const allPicked = pendingIds.length > 0 && pendingIds.every(id => picked.has(id))

  const toggle = (id: number) => setPicked(p => { const n = new Set(p); if (n.has(id)) n.delete(id); else n.add(id); return n })
  const bulk = async (action: 'approve' | 'reject') => {
    setBusy(true)
    try {
      const out = await api.bulk([...picked], action)
      toast(`${action === 'approve' ? 'Approved' : 'Rejected'} ${out.decided.length}` +
        (out.failed.length ? ` · ${out.failed.length} skipped (already decided or expired)` : ''), out.failed.length ? 'err' : 'ok')
      setPicked(new Set()); bump()
    } catch (e) { toast(e instanceof ApiError ? e.message : String(e), 'err') }
    finally { setBusy(false) }
  }

  return (
    <>
      <PageHead title={title} eyebrow={longDate(status.data?.display_date)} actions={!canEdit && <ReadOnly />} />

      <div className="filters">
            <input className="input" placeholder="Search SKU" value={q} onChange={e => setQ(e.target.value)} style={{ width: 200 }} />
            <select className="select" value={channel} onChange={e => setChannel(e.target.value)} aria-label="Channel">
              <option value="">All channels</option>
              {(status.data?.channels ?? []).map(c => <option key={c} value={c}>{channelLabel(c)}</option>)}
            </select>
            <label className="caption" style={{ display: 'inline-flex', gap: '.35rem', alignItems: 'center', cursor: 'pointer' }}>
              <input type="checkbox" checked={onlyBound} onChange={e => setOnlyBound(e.target.checked)} /> Held by a rule
            </label>
            <span className="caption">{num(total)} match</span>
            {picked.size > 0 && (
              <span className="btn-row" style={{ marginLeft: 'auto' }}>
                <span className="caption">{picked.size} selected</span>
                <button className="btn btn-sm btn-primary" disabled={busy} onClick={() => bulk('approve')}>Approve selected</button>
                <button className="btn btn-sm btn-danger" disabled={busy} onClick={() => bulk('reject')}>Reject selected</button>
              </span>
            )}
          </div>

          {recs.error ? <ErrorBox error={recs.error} what="recommendations" />
            : waitingForDay
              ? <Empty title="Calculating recommendations…">
                  Waiting for {longDate(status.data?.display_date)} prices to finish generating.
                </Empty>
            : !recs.loading && !rows.length
              ? <Empty title="Nothing awaiting a decision">
                  The next trading day brings new ones.
                </Empty>
              : <div className="table-wrap">
                  <table className="t">
                    <thead><tr>
                      {canEdit && <th style={{ width: 32 }}>
                        <input type="checkbox" aria-label="Select all pending on this page" checked={allPicked} disabled={!pendingIds.length}
                          onChange={() => setPicked(allPicked ? new Set() : new Set(pendingIds))} />
                      </th>}
                      <th title="Trading day">Day</th><th>SKU</th><th>Channel</th>
                      <th className="num" title="On the shelf now (pending), or what went on sale (decided)">Shelf now</th>
                      <th className="num" style={{ textAlign: 'center' }} title="Recommended price and where it sits in the allowed band (shaded = allowed, hollow = model's raw price, solid = final, tick = base)">Recommended</th><th className="num">Margin</th><th>Rule</th>
                      <th className="num" title="Stock this channel believes is available / actual stock">Stock</th>
                      <th>Decision</th>
                    </tr></thead>
                    <tbody>{rows.map(r => (
                      <tr key={r.id} className={picked.has(r.id) ? 'selected' : ''}>
                        {canEdit && <td>{r.status === 'pending' && <input type="checkbox" aria-label={`Select ${r.sku} ${r.channel}`} checked={picked.has(r.id)} onChange={() => toggle(r.id)} />}</td>}
                        <td className="mono">{shortDate(r.display_date)}</td>
                        <td>
                          <div className="mono"><Link to={`/products/${r.sku}`}>{r.sku}</Link></div>
                        </td>
                        <td><ChannelKey channel={r.channel} /></td>
                        <td className="num">{money(r.status === 'pending' ? r.shelf_price : r.live_price)}</td>
                        <td className="num" style={{ textAlign: 'center' }}>
                          <div style={{ display: 'inline-flex', flexDirection: 'column', alignItems: 'center', gap: '.2rem' }}>
                            <PriceMove raw={r.raw_price} final={r.final_price} base={r.base_price} />
                            <PriceBand raw={r.raw_price} final={r.final_price} base={r.base_price} floor={r.floor} ceiling={r.ceiling} width={84} />
                          </div>
                        </td>
                        <td className="num">{pct(r.margin_pct)}</td>
                        <td><BoundBadges bound={r.bound_by} conflict={r.conflict} /></td>
                        <td className="num">
                          {num(r.inventory_view)} <span className="faint">/ {num(r.true_available)}</span>
                        </td>
                        <td>{r.status === 'pending' ? <Decide rec={r} compact onDone={hold} /> :
                          <span className="btn-row" style={{ gap: '.4rem' }}><StatusBadge status={r.status} liveSource={r.live_source} />{r.decided_by && <span className="caption">{r.decided_by}</span>}</span>}</td>
                      </tr>
                    ))}</tbody>
                  </table>
                  <Pager total={total} offset={offset} limit={limit} onOffset={o => { setOffset(o); setPicked(new Set()) }} onLimit={setLimit} sizes={[10, 25, 50]} />
                </div>}
    </>
  )
}
