/**
 * Tracks requests that are taking unusually long.
 *
 * The demo backend runs on a free tier that sleeps when idle; the first
 * request after a quiet spell can take 30-60 s while it boots. Rather than
 * leaving the user staring at a spinner, any request still pending after
 * `slowAfterMs` flips a global "server is waking up" flag that the layout
 * shows as a notice.
 */

type Listener = (slow: boolean) => void

export const networkTiming = {
  /** How long a request may run before the wake-up notice appears. */
  slowAfterMs: 4000,
  /** Back-off before each retry of a safe (GET) request. */
  retryDelaysMs: [1500, 4000] as readonly number[],
}

const listeners = new Set<Listener>()
let slowRequests = 0

function emit(): void {
  const slow = slowRequests > 0
  listeners.forEach((listener) => listener(slow))
}

export function isServerSlow(): boolean {
  return slowRequests > 0
}

export function onServerSlowChange(listener: Listener): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

/** Call when a request starts; call the returned function when it settles. */
export function trackRequest(): () => void {
  let markedSlow = false
  const timer = setTimeout(() => {
    markedSlow = true
    slowRequests += 1
    emit()
  }, networkTiming.slowAfterMs)

  return () => {
    clearTimeout(timer)
    if (markedSlow) {
      slowRequests -= 1
      emit()
    }
  }
}

export function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}
