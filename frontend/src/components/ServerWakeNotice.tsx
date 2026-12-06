import { useEffect, useState } from 'react'
import { isServerSlow, onServerSlowChange } from '@/lib/serverStatus'

/** Explains a slow first request instead of leaving a silent spinner. */
export function ServerWakeNotice() {
  const [slow, setSlow] = useState(isServerSlow)

  useEffect(() => onServerSlowChange(setSlow), [])

  if (!slow) return null
  return (
    <div
      role="status"
      className="border-b border-amber-200 bg-amber-50 px-4 py-2 text-center text-sm text-amber-800 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-200"
    >
      Waking up the server… The free demo backend sleeps when idle, so the first
      request can take up to a minute. Thanks for your patience.
    </div>
  )
}
