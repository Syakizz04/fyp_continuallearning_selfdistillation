import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api, ApiError, type GlobalRule, type Preview, type SkuRule } from '../api'
import { Empty, ErrorBox, Metric, PageHead, ReadOnly, Section, Strip } from '../components/ui'
import { useApp } from '../context'
import { ago, money, pct } from '../format'
import { usePoll } from '../hooks'

// Forms hold percentages as the operator types them ("20"), the API takes
// fractions (0.2). Empty = no limit.
const toPct = (v: number | null | undefined) => (v === null || v === undefined ? '' : String(+(v * 100).toFixed(4)))
const fromPct = (s: string) => (s.trim() === '' ? null : Number(s) / 100)
const toNum = (v: number | null | undefined) => (v === null || v === undefined ? '' : String(v))
const fromNum = (s: string) => (s.trim() === '' ? null : Number(s))

function PctField({ id, label, hint, value, onChange }: { id: string; label: string; hint?: string; value: string; onChange: (v: string) => void }) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <div className="input-affix"><input id={id} className="input mono" inputMode="decimal" placeholder="no limit" value={value} onChange={e => onChange(e.target.value)} /><span>%</span></div>
      {hint && <span className="hint">{hint}</span>}
    </div>
  )
}
function MoneyField({ id, label, hint, value, onChange, placeholder }: { id: string; label: string; hint?: string; value: string; onChange: (v: string) => void; placeholder?: string }) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <div className="input-affix"><input id={id} className="input mono" inputMode="decimal" placeholder={placeholder ?? 'inherit'} value={value} onChange={e => onChange(e.target.value)} /><span>$</span></div>
      {hint && <span className="hint">{hint}</span>}
    </div>
  )
}

function PreviewLine({ p }: { p: Preview | undefined }) {
  if (!p) return null
  if (!p.pending) return <span className="caption">No pending prices to compare.</span>
  return (
    <span className="caption">
      Changes <strong style={{ color: 'var(--ink)' }}>{p.changed}</strong> of {p.pending} pending prices
      {p.examples.length > 0 && <> · e.g. <span className="mono">{p.examples[0].sku}</span> {p.examples[0].channel} {money(p.examples[0].current)} → {money(p.examples[0].draft)}</>}
    </span>
  )
}

export default function Rules() {
  const { version, toast, bump, canEdit } = useApp()
  const rules = usePoll(api.rules, null, [version])
  const products = usePoll(api.products, null)
  const pendingRecs = usePoll(() => api.recommendations({ status: 'pending', limit: 200 }), 5000, [version])
  const [params, setParams] = useSearchParams()

  // ── global ───────────────────────────────────────────────────────────────
  const [editingGlobal, setEditingGlobal] = useState(false)
  const [g, setG] = useState({ margin: '', discount: '', markup: '', cost: '' })
  const [gPreview, setGPreview] = useState<Preview>()
  const syncGlobalDraft = (r: typeof rules.data extends undefined ? never : NonNullable<typeof rules.data>['global'] | undefined) => {
    if (r) setG({ margin: toPct(r.min_margin_pct), discount: toPct(r.max_discount_pct), markup: toPct(r.max_markup_pct), cost: toPct(r.unit_cost_ratio) })
  }
  useEffect(() => {
    syncGlobalDraft(rules.data?.global)
  }, [rules.data?.global])
  const draftGlobal = (): GlobalRule => ({
    min_margin_pct: fromPct(g.margin), max_discount_pct: fromPct(g.discount),
    max_markup_pct: fromPct(g.markup), unit_cost_ratio: fromPct(g.cost) ?? 0.7,
  })
  useEffect(() => {
    if (!rules.data || !canEdit || !editingGlobal) { setGPreview(undefined); return }
    const t = window.setTimeout(() => {
      api.preview({ global_rule: draftGlobal() }).then(setGPreview).catch(() => setGPreview(undefined))
    }, 300)
    return () => window.clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [g, rules.data, editingGlobal])

  const save = async (fn: () => Promise<unknown>, msg: string) => {
    try { await fn(); toast(msg); bump() } catch (e) { toast(e instanceof ApiError ? e.message : String(e), 'err') }
  }

  // ── per-SKU (modal) ──────────────────────────────────────────────────────
  const [sku, setSku] = useState(params.get('sku') ?? '')
  const [addingSku, setAddingSku] = useState(Boolean(params.get('sku')))
  const [s, setS] = useState({ min: '', max: '', margin: '', cost: '' })
  const [sPreview, setSPreview] = useState<Preview>()
  const existing = rules.data?.skus.find(r => r.sku === sku)
  useEffect(() => {
    setS(existing ? { min: toNum(existing.min_price), max: toNum(existing.max_price), margin: toPct(existing.min_margin_pct), cost: toNum(existing.unit_cost) }
      : { min: '', max: '', margin: '', cost: '' })
  }, [sku, existing])
  const closeSkuModal = () => {
    setAddingSku(false)
    setSku('')
    if (params.has('sku')) setParams({})
  }
  useEffect(() => {
    if (!addingSku) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') closeSkuModal() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [addingSku])
  const draftSku = (): Omit<SkuRule, 'sku'> => ({
    min_price: fromNum(s.min), max_price: fromNum(s.max), min_margin_pct: fromPct(s.margin), unit_cost: fromNum(s.cost),
  })
  useEffect(() => {
    if (!addingSku || !sku || !canEdit) { setSPreview(undefined); return }
    const t = window.setTimeout(() => {
      api.preview({ sku, sku_rule: draftSku() }).then(setSPreview).catch(() => setSPreview(undefined))
    }, 300)
    return () => window.clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s, sku, addingSku])
  const base = products.data?.find(p => p.sku === sku)?.base_price
  const ratio = rules.data?.global.unit_cost_ratio ?? 0.7

  // ── per-SKU (inline row edit) ────────────────────────────────────────────
  const [editingSku, setEditingSku] = useState<string | null>(null)
  const [inline, setInline] = useState({ min: '', max: '', margin: '', cost: '' })
  const startInline = (r: SkuRule) => {
    setEditingSku(r.sku)
    setInline({
      min: toNum(r.min_price), max: toNum(r.max_price),
      margin: toPct(r.min_margin_pct), cost: toNum(r.unit_cost),
    })
  }
  const saveInline = (targetSku: string) => save(async () => {
    await api.putSku(targetSku, {
      min_price: fromNum(inline.min), max_price: fromNum(inline.max),
      min_margin_pct: fromPct(inline.margin), unit_cost: fromNum(inline.cost),
    })
    setEditingSku(null)
  }, `Rule saved for ${targetSku}`)
  const onInlineKey = (e: React.KeyboardEvent, targetSku: string) => {
    if (e.key === 'Enter') { e.preventDefault(); void saveInline(targetSku) }
    else if (e.key === 'Escape') { e.preventDefault(); setEditingSku(null) }
  }

  const gr = rules.data?.global
  const skuTable = (edit: boolean) => (
    <Section title="Per SKU rule"
      actions={edit ? <button className="btn btn-sm btn-primary" onClick={() => { setSku(''); setAddingSku(true) }}>Add rule</button> : undefined}>
      {!rules.data?.skus.length ? <Empty title="No product rules" /> : (
        <div className="table-wrap">
          <table className="t">
            <thead><tr><th>SKU</th><th className="num">Min price</th><th className="num">Max price</th><th className="num">Min margin</th><th className="num">Unit cost</th><th>Changed</th>{edit && <th />}</tr></thead>
            <tbody>{rules.data.skus.map(r => {
              const isEditing = edit && editingSku === r.sku
              const pBase = products.data?.find(p => p.sku === r.sku)?.base_price
              if (isEditing) {
                return (
                  <tr key={r.sku} className="selected">
                    <td>
                      <div className="mono">{r.sku}</div>
                      {pBase != null && <div className="caption">base {money(pBase)}</div>}
                    </td>
                    <td className="num">
                      <div className="input-affix" style={{ width: 96, marginLeft: 'auto' }}>
                        <input className="input mono" aria-label={`Min price for ${r.sku}`} inputMode="decimal" placeholder="none"
                          value={inline.min} onChange={e => setInline({ ...inline, min: e.target.value })} onKeyDown={e => onInlineKey(e, r.sku)} />
                        <span>$</span>
                      </div>
                    </td>
                    <td className="num">
                      <div className="input-affix" style={{ width: 96, marginLeft: 'auto' }}>
                        <input className="input mono" aria-label={`Max price for ${r.sku}`} inputMode="decimal" placeholder="none"
                          value={inline.max} onChange={e => setInline({ ...inline, max: e.target.value })} onKeyDown={e => onInlineKey(e, r.sku)} />
                        <span>$</span>
                      </div>
                    </td>
                    <td className="num">
                      <div className="input-affix" style={{ width: 96, marginLeft: 'auto' }}>
                        <input className="input mono" aria-label={`Min margin for ${r.sku}`} inputMode="decimal" placeholder="global"
                          value={inline.margin} onChange={e => setInline({ ...inline, margin: e.target.value })} onKeyDown={e => onInlineKey(e, r.sku)} />
                        <span>%</span>
                      </div>
                    </td>
                    <td className="num">
                      <div className="input-affix" style={{ width: 96, marginLeft: 'auto' }}>
                        <input className="input mono" aria-label={`Unit cost for ${r.sku}`} inputMode="decimal"
                          placeholder={pBase ? (pBase * ratio).toFixed(2) : 'assumed'}
                          value={inline.cost} onChange={e => setInline({ ...inline, cost: e.target.value })} onKeyDown={e => onInlineKey(e, r.sku)} />
                        <span>$</span>
                      </div>
                    </td>
                    <td className="caption">{r.updated_by} · {ago(r.updated_at)}</td>
                    <td className="tight">
                      <div className="btn-row" style={{ flexWrap: 'nowrap' }}>
                        <button className="btn btn-sm btn-primary" onClick={() => saveInline(r.sku)}>Save</button>
                        <button className="btn btn-sm btn-ghost" onClick={() => setEditingSku(null)}>Cancel</button>
                      </div>
                    </td>
                  </tr>
                )
              }
              return (
                <tr key={r.sku}>
                  <td>
                    <div className="mono">{r.sku}</div>
                    {pBase != null && <div className="caption">base {money(pBase)}</div>}
                  </td>
                  <td className="num">{money(r.min_price)}</td><td className="num">{money(r.max_price)}</td>
                  <td className="num">{r.min_margin_pct === null ? <span className="faint">global</span> : pct(r.min_margin_pct)}</td>
                  <td className="num" title={r.unit_cost === null ? `Assumed (${pct(ratio)} of base price)` : undefined}>
                    {r.unit_cost === null ? (pBase != null ? <span className="faint">{money(pBase * ratio)}</span> : <span className="faint">assumed</span>) : money(r.unit_cost)}
                  </td>
                  <td className="caption">{r.updated_by} · {ago(r.updated_at)}</td>
                  {edit && (
                    <td className="tight">
                      <div className="btn-row" style={{ flexWrap: 'nowrap' }}>
                        <button className="btn btn-sm" onClick={() => startInline(r)}>Edit</button>
                        <button className="btn btn-sm btn-danger" onClick={() => save(async () => {
                          await api.deleteSku(r.sku)
                          if (editingSku === r.sku) setEditingSku(null)
                        }, `Removed the rule for ${r.sku}`)}>Delete</button>
                      </div>
                    </td>
                  )}
                </tr>
              )
            })}</tbody>
          </table>
        </div>
      )}
    </Section>
  )

  const limit = (v: number | null | undefined) => (v === null || v === undefined ? 'none' : pct(v))
  const hasGlobalRule = gr != null && (gr.min_margin_pct !== null || gr.max_discount_pct !== null || gr.max_markup_pct !== null)
  const openGlobalEdit = () => { syncGlobalDraft(gr); setEditingGlobal(true) }
  const saveGlobal = () => save(async () => {
    await api.putGlobal(draftGlobal())
    setEditingGlobal(false)
  }, 'Global rule saved')
  const clearGlobal = () => save(async () => {
    await api.putGlobal({
      min_margin_pct: null, max_discount_pct: null, max_markup_pct: null,
      unit_cost_ratio: gr?.unit_cost_ratio ?? 0.7,
    })
    setEditingGlobal(false)
  }, 'Global rule cleared')

  const customCount = rules.data?.skus.length ?? 0
  const totalProducts = products.data?.length ?? 0
  const inheritingCount = Math.max(0, totalProducts - customCount)
  const pendingList = pendingRecs.data ?? []
  const heldCount = pendingList.filter(r => r.bound_by.length > 0 || r.conflict).length
  const headEyebrow = totalProducts > 0
    ? `${customCount} custom SKU${customCount === 1 ? '' : 's'} · ${inheritingCount} inheriting global`
      + (pendingList.length > 0 ? ` · ${heldCount} of ${pendingList.length} today's prices held by rules` : '')
    : undefined

  const globalStrip = (
    <Strip cols={4}>
      <Metric label="Minimum margin" value={limit(gr?.min_margin_pct)} foot="floor = cost ÷ (1 − margin)" />
      <Metric label="Max discount" value={limit(gr?.max_discount_pct)} foot="below base price" />
      <Metric label="Max markup" value={limit(gr?.max_markup_pct)} foot="above base price" />
      <Metric label="Assumed unit cost" value={limit(gr?.unit_cost_ratio)} foot="fixed share of base · override per SKU" />
    </Strip>
  )

  if (!canEdit) {
    return (
      <>
        <PageHead title="Pricing rules" eyebrow={headEyebrow} actions={<ReadOnly />} />
        {rules.error && <ErrorBox error={rules.error} what="pricing rules" />}
        <Section title="Global rule" caption={gr?.updated_by ? `last changed by ${gr.updated_by} · ${ago(gr.updated_at)}` : undefined}>
          {hasGlobalRule ? globalStrip : <Empty title="No global rule set">Prices follow each channel's model unless a per-SKU rule applies.</Empty>}
        </Section>
        {skuTable(false)}
      </>
    )
  }

  return (
    <>
      <PageHead title="Pricing rules" eyebrow={headEyebrow} />

      {rules.error && <ErrorBox error={rules.error} what="pricing rules" />}

      <Section title="Global rule"
        caption={gr?.updated_by ? `last changed by ${gr.updated_by} · ${ago(gr.updated_at)}` : undefined}
        actions={!editingGlobal && hasGlobalRule ? (
          <div className="btn-row">
            <button className="btn btn-sm" onClick={openGlobalEdit}>Edit</button>
            <button className="btn btn-sm btn-danger" onClick={clearGlobal}>Clear</button>
          </div>
        ) : undefined}>
        {editingGlobal ? (
          <div className="card">
            <div className="grid grid-4 grid-gap">
              <PctField id="g-margin" label="Minimum margin" hint="floor = cost ÷ (1 − margin)" value={g.margin} onChange={v => setG({ ...g, margin: v })} />
              <PctField id="g-discount" label="Max discount" hint="model range: −10%" value={g.discount} onChange={v => setG({ ...g, discount: v })} />
              <PctField id="g-markup" label="Max markup" hint="model range: +10%" value={g.markup} onChange={v => setG({ ...g, markup: v })} />
              <PctField id="g-cost" label="Assumed unit cost" hint="share of base price" value={g.cost} onChange={v => setG({ ...g, cost: v })} />
            </div>
            <div className="btn-row" style={{ marginTop: '1rem' }}>
              <button className="btn btn-primary" onClick={saveGlobal}>Save rule</button>
              <button className="btn btn-ghost" onClick={() => setEditingGlobal(false)}>Cancel</button>
              <PreviewLine p={gPreview} />
            </div>
          </div>
        ) : hasGlobalRule ? (
          globalStrip
        ) : (
          <Empty title="No global rule set">
            <div>Prices follow each channel's model unless a per-SKU rule applies.</div>
            <div style={{ marginTop: '.75rem' }}>
              <button className="btn btn-primary" onClick={openGlobalEdit}>Add rule</button>
            </div>
          </Empty>
        )}
      </Section>

      {skuTable(true)}

      {addingSku && (
        <div className="modal-backdrop" onClick={closeSkuModal}>
          <div className="modal" role="dialog" aria-modal="true" aria-label="Add per SKU rule" onClick={e => e.stopPropagation()}>
            <div className="modal-head">
              <h2>{existing ? `Update rule for ${sku}` : 'Add per SKU rule'}</h2>
              <button className="btn btn-sm btn-ghost" aria-label="Close" onClick={closeSkuModal}>✕</button>
            </div>
            <div className="field" style={{ marginBottom: '1rem' }}>
              <label htmlFor="s-sku">Product</label>
              <select id="s-sku" className="select mono" value={sku} onChange={e => { setSku(e.target.value); setParams(e.target.value ? { sku: e.target.value } : {}) }}>
                <option value="">Choose a product</option>
                {(products.data ?? []).map(p => <option key={p.sku} value={p.sku}>{p.sku}</option>)}
              </select>
              {sku && <span className="hint">base price {money(base)}{existing ? ' · has a custom rule' : ''}</span>}
            </div>
            <div className="grid grid-2 grid-gap">
              <MoneyField id="s-min" label="Minimum price" value={s.min} onChange={v => setS({ ...s, min: v })} />
              <MoneyField id="s-max" label="Maximum price" value={s.max} onChange={v => setS({ ...s, max: v })} />
              <PctField id="s-margin" label="Minimum margin" hint="blank = global" value={s.margin} onChange={v => setS({ ...s, margin: v })} />
              <MoneyField id="s-cost" label="Unit cost" value={s.cost} onChange={v => setS({ ...s, cost: v })}
                placeholder={base ? `${(base * ratio).toFixed(2)} (assumed)` : 'assumed'} hint="blank = assumed" />
            </div>
            <div className="btn-row" style={{ marginTop: '1.25rem' }}>
              <button className="btn btn-primary" disabled={!sku} onClick={() => save(async () => {
                await api.putSku(sku, draftSku())
                closeSkuModal()
              }, `Rule saved for ${sku}`)}>Save rule</button>
              <button className="btn btn-ghost" onClick={closeSkuModal}>Cancel</button>
              {sku && <PreviewLine p={sPreview} />}
            </div>
          </div>
        </div>
      )}
    </>
  )
}
