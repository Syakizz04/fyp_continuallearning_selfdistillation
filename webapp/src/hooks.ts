import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from './api'

export interface Poll<T> {
  data: T | undefined
  error: ApiError | undefined
  /** true only before the first response - later refetches keep the frame */
  loading: boolean
  /** a refetch is in flight while older data is still on screen */
  refreshing: boolean
  refresh: () => void
}

const pollCache = new Map<string, unknown>()

function cacheKey(fn: () => Promise<unknown>, deps: unknown[]): string {
  try {
    return `${fn.toString()}::${JSON.stringify(deps)}`
  } catch {
    return fn.toString()
  }
}

/**
 * Fetch now, then every `ms`. Keeps the last successful response in an
 * in-memory cache so switching tabs renders immediately instead of flashing
 * empty/loading states, and refreshes silently in the background. Pauses while
 * the tab is hidden so a forgotten window doesn't hammer the nodes.
 */
export function usePoll<T>(fn: () => Promise<T>, ms: number | null, deps: unknown[] = []): Poll<T> {
  const key = cacheKey(fn, deps)
  const cached = pollCache.has(key) ? (pollCache.get(key) as T) : undefined
  const [data, setData] = useState<T | undefined>(cached)
  const [error, setError] = useState<ApiError>()
  const [loading, setLoading] = useState(cached === undefined)
  const [refreshing, setRefreshing] = useState(false)
  const fnRef = useRef(fn)
  fnRef.current = fn
  const keyRef = useRef(key)
  keyRef.current = key
  const hasDataRef = useRef(cached !== undefined)
  hasDataRef.current = data !== undefined
  const failuresRef = useRef(0)
  const seq = useRef(0)

  const run = useCallback(async () => {
    const mine = ++seq.current
    const activeKey = keyRef.current
    setRefreshing(true)
    try {
      const out = await fnRef.current()
      if (mine === seq.current) {
        pollCache.set(activeKey, out)
        failuresRef.current = 0
        setData(out)
        setError(undefined)
      }
    } catch (e) {
      if (mine === seq.current) {
        failuresRef.current += 1
        // Only surface an error if we have nothing to show yet or two polls
        // fail in a row, avoiding transient "unreachable" flashes mid-tick.
        if (!hasDataRef.current || failuresRef.current >= 2) {
          setError(e instanceof ApiError ? e : new ApiError(0, String(e)))
        }
      }
    } finally {
      if (mine === seq.current) { setLoading(false); setRefreshing(false) }
    }
  }, [])

  useEffect(() => {
    const hit = pollCache.has(key) ? (pollCache.get(key) as T) : undefined
    failuresRef.current = 0
    if (hit !== undefined) {
      setData(hit)
      setLoading(false)
      setError(undefined)
    } else {
      setLoading(true)
    }
    run()
    if (ms === null) return
    const id = window.setInterval(() => { if (!document.hidden) run() }, ms)
    return () => window.clearInterval(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)

  return { data, error, loading, refreshing, refresh: run }
}

/**
 * Client-side paging for a short list that refreshes underneath you. Returns
 * the current page's rows and props for <Pager>. If the list shrinks below the
 * page being read (warnings expire, a held price gets decided), it falls back
 * to the last page that still exists rather than showing an empty one.
 */
export function usePaged<T>(items: T[], size: number) {
  const [offset, setOffset] = useState(0)
  const last = Math.max(0, Math.ceil(items.length / size) - 1) * size
  const at = Math.min(offset, last)
  return {
    rows: items.slice(at, at + size),
    /** spread into <Pager>; render it only when `many` */
    pager: { total: items.length, offset: at, limit: size, onOffset: setOffset },
    many: items.length > size,
  }
}
