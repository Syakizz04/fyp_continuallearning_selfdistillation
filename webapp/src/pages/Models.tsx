import { api, type RetrainHistoryItem } from '../api'
import { CheckPanels } from '../charts/Charts'
import { Sparkline } from '../charts/Micro'
import { ChannelKey, Empty, ErrorBox, PageHead, Pager, Section } from '../components/ui'
import { ago, channelColor, num, shortDate } from '../format'
import { usePaged, usePoll } from '../hooks'

const KIND = { forecasting: 'Demand forecaster', rl: 'Pricing model' } as const

/** Where a channel's latest model update was trained: on a retrain worker's GPU
 *  elsewhere on the network, or on this machine (by design or as a fallback). */
function trainedOn(history: RetrainHistoryItem[] | undefined) {
  const last = [...(history ?? [])].reverse().find(r => r.ok && r.trained_on)
  if (!last) return null
  const hw = last.device?.startsWith('cuda') ? 'GPU' : 'CPU'
  const secs = last.duration_s == null ? '' : ` · ${num(last.duration_s, 0)} s`
  const where = last.trained_on!.startsWith('remote:')
    ? `${last.trained_on!.slice('remote:'.length)} ${hw}` : `This machine ${hw}`
  return { text: where + secs, fallback: last.fallback_reason ?? null, device: last.device ?? '' }
}

type Tone = 'good' | 'warn' | 'alert' | ''
/** A manager's reading of one detector: plain words, from the same numbers the
 * Details table shows. `margin` is how close to its alarm line counts as slipping. */
function verdict(value: number | null | undefined, line: number | null | undefined,
                 dir: 'above' | 'below', warmupLeft: number | null | undefined): { text: string; tone: Tone; tip?: string } {
  if (warmupLeft) {
    return {
      text: `Calibrating · ${warmupLeft}d`,
      tone: '',
      tip: `Collecting ${warmupLeft} more day${warmupLeft === 1 ? '' : 's'} of baseline readings to set the drift threshold`,
    }
  }
  if (value == null || line == null) return { text: 'No reading', tone: '' }
  const bad = dir === 'above' ? value > line : value < line
  const near = dir === 'above' ? value > line * 0.92 : value < line * 1.05
  return bad
    ? { text: 'Drift detected', tone: 'alert', tip: 'Past the drift threshold; retraining triggers after consecutive breaches' }
    : near
      ? { text: 'Near threshold', tone: 'warn', tip: 'Close to the drift alarm line' }
      : { text: 'Healthy', tone: 'good' }
}
const TONE_COLOR: Record<Tone, string> = { good: 'var(--good)', warn: 'var(--warn)', alert: 'var(--alert)', '': 'var(--muted)' }

export default function Models() {
  const models = usePoll(() => api.models(240), 4000)
  const d = models.data
  const nodes = d?.nodes ?? []
  const online = nodes.filter(n => n.online && n.drift)
  const events = online.flatMap(n => n.drift!.events).sort((a, b) => b.tick - a.tick || a.node.localeCompare(b.node))
  const eventPage = usePaged(events, 5)
  // A realised-demand threshold is calibrated per node, like the rolling floor.
  const fcLive = online.some(n => n.drift?.status.fc_signal === 'realised')
  const fcThr = fcLive ? null : online[0]?.drift?.status.fc_threshold ?? null
  // A rolling floor is calibrated per node, so one line cannot stand for all.
  const rlThr = online.some(n => n.drift?.status.rl_detector === 'rolling') ? null
    : online[0]?.drift?.status.rl_threshold ?? null
  const series = online.map(n => ({ node: n.node, rows: n.drift!.stream }))
  // Each channel's own floor (rolling mode calibrates one per channel).
  const panels = online.map(n => ({ node: n.node, rows: n.drift!.stream, threshold: n.drift!.status.rl_threshold ?? rlThr }))
  const fcPanels = online.map(n => ({ node: n.node, rows: n.drift!.stream, threshold: n.drift!.status.fc_threshold ?? fcThr }))
  const hasMase = series.some(s => s.rows.some(r => r.mase !== null))

  return (
    <>
      <PageHead title="Model health" />

      {models.error && <ErrorBox error={models.error} what="model health" />}

      <div className="strip grid-3">
        {nodes.map(n => {
          const h = n.health, st = n.drift?.status, fc = h?.forecaster
          return (
            <div className="tile" key={n.node}>
              <div className="card-title">
                <ChannelKey channel={n.node} />
                <span className="right">{!n.online ? <span className="badge badge-alert">Unreachable</span>
                  : h?.retrain_in_flight ? <span className="badge badge-warn">Updating</span>
                  : <span className="badge badge-good">Serving</span>}</span>
              </div>
              {!n.online ? <div className="caption" style={{ marginTop: '.5rem' }}>{n.error}</div> : (
                <>
                  {(() => {
                    const f = verdict(st?.last_mase, st?.fc_threshold, 'above', st?.fc_warmup_left)
                    const r = verdict(st?.last_profit_index, st?.rl_threshold, 'below', st?.rl_warmup_left)
                    return (
                      <table className="kv" style={{ margin: '.55rem 0 .25rem' }}><tbody>
                        <tr>
                          <td>Forecasts</td>
                          <td title={f.tip}><span className="dot" style={{ background: TONE_COLOR[f.tone], marginRight: '.4rem' }} />{f.text}</td>
                        </tr>
                        <tr>
                          <td>Pricing</td>
                          <td title={r.tip}><span className="dot" style={{ background: TONE_COLOR[r.tone], marginRight: '.4rem' }} />{r.text}</td>
                        </tr>
                      </tbody></table>
                    )
                  })()}
                  {h?.retrain_in_flight && <div className="caption" style={{ marginBottom: '.2rem' }}>Retraining now; current model keeps serving.</div>}
                  <div className="metric-row" style={{ margin: '.7rem 0 .5rem' }}>
                    <div>
                      <div className="metric-label" title="Actual margin captured vs the pricer's baseline markup. Below the floor two days running triggers a retrain.">Markup index</div>
                      <div className="metric-value">{num(st?.last_profit_index, 2)}</div>
                    </div>
                    <Sparkline data={(n.drift?.stream ?? []).filter(r => r.profit_index != null).slice(-40).map(r => ({ label: shortDate(r.display_date), v: r.profit_index }))}
                      reference={st?.rl_threshold} width={120} height={34} fmt={v => v.toFixed(3)} color={channelColor(n.node)} />
                  </div>
                  <details style={{ marginTop: '.3rem' }}>
                  <summary className="caption" style={{ cursor: 'pointer' }}>Details</summary>
                  <table className="kv"><tbody>
                    <tr><td title="Retrain when the markup index is below this two days running. Provisional: set from the new model's first week and refined daily until its full calibration">Pricing floor</td><td>{st?.rl_provisional ? `${num(st.rl_threshold, 3)} · provisional` : st?.rl_warmup_left ? `calibrating · ${st.rl_warmup_left}d` : num(st?.rl_threshold, 3)}</td></tr>
                    <tr><td>Version</td><td>v{num(h?.model_generation)}</td></tr>
                    <tr><td>Forecaster</td><td>{fc?.forecaster_generation ? `${shortDate(fc.forecaster_updated_sim_date)} · ${fc.forecaster_generation}×` : 'base'}</td></tr>
                    <tr><td title="Mean absolute scaled error; below 1 beats a naive forecast">Forecast MASE</td><td>{num(st?.last_mase, 3)}</td></tr>
                    <tr><td title="Retrain the forecaster when MASE is above this several checks running">Forecast alarm</td><td>{st?.fc_provisional ? `${num(st.fc_threshold, 3)} · provisional` : st?.fc_warmup_left ? `calibrating · ${st.fc_warmup_left}d` : num(st?.fc_threshold, 3)}</td></tr>
                    <tr><td>Last forecast check</td><td>{h?.last_fc_check ? ago(h.last_fc_check.ts) : 'not yet'}</td></tr>
                    <tr><td>Checks · warnings</td><td>{num(st?.checks)} · {num(st?.n_events)}</td></tr>
                    {(() => {
                      const t = trainedOn(n.model?.history)
                      return t && <tr><td title="Which machine ran this channel's latest model update">Last update trained on</td>
                        <td title={t.fallback ? `Retrain worker unavailable: ${t.fallback}` : t.device}>
                          {t.text}{t.fallback && <> <span className="badge badge-warn">fallback</span></>}</td></tr>
                    })()}
                  </tbody></table>
                  </details>
                </>
              )}
            </div>
          )
        })}
      </div>


      <Section title="Daily pricing check · markup index">
        <div className="card">
          {!series.length ? <Empty title="No checks yet" />
            : <CheckPanels series={panels} metric="profit_index" events={events} label="markup index" />}
        </div>
      </Section>

      <Section title={fcLive ? 'Daily forecast check · MASE on realised demand' : 'Weekly forecast check · MASE'}>
        <div className="card">
          {!hasMase ? <Empty title="No forecast checks yet">{fcLive
              ? 'The first runs once a channel has traded a full 14-day forecast horizon.'
              : 'The first runs after a week of trading.'}</Empty>
            : <CheckPanels series={fcPanels} metric="mase" events={events} label="MASE" fmt={v => num(v, 2)} />}
        </div>
      </Section>

      <Section title="Model alerts">
        {!events.length ? <Empty title="Models are behaving as usual" /> : (
          <div className="table-wrap">
            <table className="t">
              <thead><tr><th>Trading day</th><th>Channel</th><th>Model</th><th className="num">Value</th><th className="num">Threshold</th></tr></thead>
              <tbody>{eventPage.rows.map(e => (
                <tr key={`${e.node}-${e.tick}-${e.kind}`}>
                  <td className="mono">{shortDate(e.display_date ?? e.sim_date)}</td>
                  <td><ChannelKey channel={e.node} /></td>
                  <td>{KIND[e.kind]}</td>
                  <td className="num">{num(e.value, 3)}</td>
                  <td className="num faint">{e.kind === 'rl' ? '< ' : '> '}{num(e.threshold, 3)}</td>
                </tr>
              ))}</tbody>
            </table>
            {eventPage.many && <Pager {...eventPage.pager} />}
          </div>
        )}
      </Section>

      <Section title="Model versions">
        {!d?.versions.length ? <Empty title="No retrains yet" /> : (
          <div className="table-wrap">
            <table className="t">
              <thead><tr><th>Trading day</th><th>Channel</th><th>Model</th><th className="num">Version</th><th>Why</th><th className="num">Took</th><th>Result</th></tr></thead>
              <tbody>{d.versions.map(v => (
                <tr key={v.id}>
                  <td className="mono">{shortDate(v.display_date ?? v.sim_date)}</td>
                  <td><ChannelKey channel={v.node} /></td>
                  <td>{KIND[v.kind] ?? v.kind}</td>
                  <td className="num">v{v.generation}</td>
                  <td className="muted">{v.reason}</td>
                  <td className="num">{v.duration_s ? `${num(v.duration_s, 0)} s` : '—'}</td>
                  <td>{v.error ? <span className="badge badge-alert" title={v.error}>Failed</span>
                    : v.skipped ? <span className="badge">Skipped</span>
                    : v.ok === 0 ? <span className="badge badge-warn">Kept old model</span>
                    : <span className="badge badge-good">Deployed</span>}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        )}
      </Section>
    </>
  )
}
