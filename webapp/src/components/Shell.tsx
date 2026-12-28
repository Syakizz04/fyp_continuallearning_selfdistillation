import { type ComponentType, type ReactNode, type SVGProps, useEffect, useState } from 'react'
import { Link, NavLink } from 'react-router-dom'
import { api, ApiError } from '../api'
import { useAuth } from '../auth'
import { useApp } from '../context'
import { channelLabel, longDate, shortDate } from '../format'
import { Callout } from './ui'
import { IconBox, IconClock, IconGrid, IconPlay, IconPulse, IconSliders, IconSync, IconTag, IconUser } from './icons'

type Icon = ComponentType<SVGProps<SVGSVGElement>>
interface NavItem { to: string; label: string; icon: Icon; end?: boolean; count?: boolean; operator?: boolean }

const NAV: NavItem[] = [
  { to: '/', label: 'Overview', icon: IconGrid, end: true },
  { to: '/products', label: 'Products', icon: IconBox },
  { to: '/recommendations', label: 'Recommendations', icon: IconTag, count: true },
  { to: '/rules', label: 'Pricing rules', icon: IconSliders },
]
const NAV_SYSTEM: NavItem[] = [
  { to: '/inventory', label: 'Stock & sync', icon: IconSync },
  { to: '/models', label: 'Model health', icon: IconPulse },
  { to: '/history', label: 'History', icon: IconClock },
  // Running the system, not looking at it: viewers don't see these.
  { to: '/simulation', label: 'Simulation', icon: IconPlay, operator: true },
  { to: '/accounts', label: 'Accounts', icon: IconUser, operator: true },
]

/** Shown on every page while any channel is cut off. */
function OfflineBanner() {
  const { status } = useApp()
  const off = status.data?.sim?.partition ?? []
  if (!off.length) return null
  const names = off.map(channelLabel).join(', ')
  return (
    <div style={{ marginBottom: '1rem' }}>
      <Callout kind="warn">
        <strong>{names} {off.length > 1 ? 'are' : 'is'} offline</strong>: can't reach central stock, selling from the stock {off.length > 1 ? 'they hold' : 'it holds'} until reconnected.{' '}
        <Link to="/inventory">Stock &amp; sync</Link>
      </Callout>
    </div>
  )
}

/** How long the current model-update hold has lasted, measured in this
 * browser from the moment it first saw the hold. null when nothing is held. */
function useHoldSince(waiting: string[] | undefined): number | null {
  const key = (waiting ?? []).join(',')
  const [since, setSince] = useState<number | null>(null)
  const [, tick] = useState(0)
  useEffect(() => { setSince(key ? Date.now() : null) }, [key])
  useEffect(() => {
    if (!key) return
    const t = setInterval(() => tick(n => n + 1), 15000)
    return () => clearInterval(t)
  }, [key])
  return since
}

const minutes = (ms: number) => {
  const m = Math.floor(ms / 60000)
  return m < 1 ? '<1 min' : m === 1 ? '1 min' : `${m} min`
}

const MODE: Record<string, string> = {
  starting: 'Setting up', resetting: 'Resetting', paused: 'Paused', playing: 'Running',
  finished: 'Run complete', error: 'Error',
}

function Clock() {
  const { status, toast, bump, canEdit } = useApp()
  const s = status.data
  const sim = s?.sim
  const waiting = sim?.waiting_for ?? []
  const offline = sim?.partition ?? []
  const shock = sim?.shock ?? null
  const holding = waiting.length > 0
  const since = useHoldSince(waiting)
  const act = async (a: 'play' | 'pause' | 'step') => {
    try { await api.simAction(a); bump() } catch (e) { toast(e instanceof ApiError ? e.message : String(e), 'err') }
  }
  const busy = !canEdit || !sim || ['starting', 'resetting', 'error', 'finished'].includes(sim.mode)

  let statusCls = 'clock-status'
  let line1: ReactNode = <span style={{ color: 'var(--ink-2)' }}>All models serving</span>
  let line2: ReactNode = 'All channels online'
  let statusTip: string | undefined
  if (!sim) {
    line1 = 'Simulator offline'
    line2 = 'Waiting for services…'
  } else if (holding) {
    statusCls = 'clock-status warn'
    const names = waiting.map(channelLabel).join(', ')
    line1 = <><strong>{names}</strong> retraining{since != null && <> · {minutes(Date.now() - since)}</>}</>
    line2 = 'Current model serving'
    statusTip = 'Model updates count as overnight work: the next trading day opens once the new model is serving'
  } else if (offline.length) {
    statusCls = 'clock-status warn'
    const names = offline.map(channelLabel).join(', ')
    line1 = <><strong>{names}</strong> offline</>
    line2 = 'Using local stock quota'
  } else if (shock) {
    statusCls = 'clock-status accent'
    line1 = <><strong>Demand ×{shock.multiplier}</strong> shock</>
    line2 = `Until ${shortDate(shock.display_until ?? shock.until_date)}`
  }

  return (
    <div className={`foot-block${holding ? ' holding' : ''}`}>
      <div className="clock-head">
        <div className="label">Trading day</div>
        {holding && <span className="badge badge-warn">Updating</span>}
      </div>
      <div className="clock-value" style={{ marginTop: '.2rem' }}>{longDate(s?.display_date)}</div>
      <div className="clock-meta">
        {sim ? <>{sim.mode === 'playing' && holding ? 'Holding' : (MODE[sim.mode] ?? sim.mode)} · day {Math.min(sim.tick + 1, sim.total)}/{sim.total}</> : 'simulator offline'}
      </div>
      <div className={statusCls} role="status" title={statusTip}>
        <span>{line1}</span>
        <span>{line2}</span>
      </div>
      {sim && canEdit && (
        <div className="clock-ctrl">
          {sim.mode === 'playing'
            ? <button className="btn btn-sm" disabled={!canEdit} onClick={() => act('pause')}>Pause</button>
            : <button className="btn btn-sm" disabled={busy} onClick={() => act('play')}>Play</button>}
          <button className="btn btn-sm" disabled={busy || sim.mode === 'playing'} onClick={() => act('step')}>Next day</button>
          <Link className="btn btn-sm btn-ghost" to="/simulation" style={{ flex: '0 0 auto', padding: '.28rem .55rem' }}>⋯</Link>
        </div>
      )}
      <div className="foot-services"><ServiceDots /></div>
    </div>
  )
}

function ServiceDots() {
  const { status } = useApp()
  const s = status.data?.services
  if (status.error && !s) return <div className="caption"><span className="dot dot-alert" /> Gateway offline</div>
  if (!s) return null
  const down = Object.entries(s).filter(([, ok]) => !ok).map(([k]) => k)
  return (
    <div className="caption" style={{ display: 'flex', gap: '.45rem', alignItems: 'center' }}
      title={Object.entries(s).map(([k, ok]) => `${k}: ${ok ? 'up' : 'DOWN'}`).join('\n')}>
      <span className={`dot ${down.length ? 'dot-alert' : 'dot-good'}`} />
      {down.length ? `${down.join(', ')} down` : `${Object.keys(s).length} services up`}
    </div>
  )
}

function UserField() {
  const { me, signOut } = useAuth()
  return (
    <div className="whoami" title={`Signed in as ${me.username} (${me.role})`}>
      <span className="whoami-mark" aria-hidden>{me.username.slice(0, 1)}</span>
      <span className="whoami-name"><span className="mono">{me.username}</span><span className="role">{me.role}</span></span>
      <button className="btn btn-sm btn-ghost" style={{ marginLeft: 'auto' }} onClick={signOut}>Sign out</button>
    </div>
  )
}

function ThemeToggle() {
  const [dark, setDark] = useState(() => document.documentElement.dataset.theme === 'dark')
  const toggle = () => {
    const next = !dark
    setDark(next)
    if (next) {
      document.documentElement.dataset.theme = 'dark'
      localStorage.setItem('shelfsense_theme', 'dark')
    } else {
      delete document.documentElement.dataset.theme
      localStorage.setItem('shelfsense_theme', 'light')
    }
  }
  return (
    <button className="btn btn-sm btn-ghost" style={{ marginLeft: 'auto', padding: '.2rem .4rem' }}
      onClick={toggle} title={dark ? 'Switch to light mode' : 'Switch to dark mode'}
      aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}>
      {dark ? (
        <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" width="14" height="14">
          <circle cx="8" cy="8" r="3" />
          <path d="M8 1.5v1.5M8 13v1.5M1.5 8H3M13 8h1.5M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M12.6 3.4l-1.1 1.1M4.5 11.5l-1.1 1.1" />
        </svg>
      ) : (
        <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" width="14" height="14">
          <path d="M13 9.5A5.5 5.5 0 0 1 6.5 3a5.5 5.5 0 1 0 6.5 6.5Z" />
        </svg>
      )}
    </button>
  )
}

export function Shell({ children }: { children: ReactNode }) {
  const { status, canEdit } = useApp()
  const pending = status.data?.counts.pending ?? 0
  const visible = (items: NavItem[]) => items.filter(n => canEdit || !n.operator)
  const item = (n: NavItem) => (
    <NavLink key={n.to} to={n.to} end={n.end} className={({ isActive }) => (isActive ? 'active' : '')}>
      <n.icon className="nav-icon" width={15} height={15} strokeWidth={1.5} strokeLinecap="square" strokeLinejoin="miter" />
      {n.label}
      {n.count && pending > 0 && <span className="nav-count">{pending}</span>}
    </NavLink>
  )
  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand" style={{ justifyContent: 'space-between' }}>
          <Link to="/" title="Home" style={{ display: 'flex', alignItems: 'center', gap: '.65rem', color: 'inherit', textDecoration: 'none' }}>
            <div className="brand-mark" aria-hidden />
            <div className="brand-name">Shelfsense</div>
          </Link>
          <ThemeToggle />
        </div>
        <nav className="nav">
          {visible(NAV).map(item)}
          <div className="nav-section">System</div>
          {visible(NAV_SYSTEM).map(item)}
        </nav>
        <div className="sidebar-foot">
          <Clock />
          <div className="foot-block"><UserField /></div>
        </div>
      </aside>
      <main className="main"><div className="page"><OfflineBanner />{children}</div></main>
    </div>
  )
}
