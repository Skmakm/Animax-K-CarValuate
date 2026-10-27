import { formatCurrency } from '@/lib/format'

interface ConfidenceBandProps {
  low: number
  high: number
  price: number
  currency?: string
}

export function ConfidenceBand({
  low,
  high,
  price,
  currency = 'USD',
}: ConfidenceBandProps) {
  const span = Math.max(high - low, 1)
  const markerPct = Math.min(98, Math.max(2, ((price - low) / span) * 100))

  return (
    <div>
      <div
        role="img"
        aria-label={`Estimate ${formatCurrency(price, currency)} within a confidence range of ${formatCurrency(low, currency)} to ${formatCurrency(high, currency)}`}
        className="relative h-2.5 rounded-full bg-gradient-to-r from-brand-200 via-brand-500 to-brand-200 dark:from-brand-900 dark:via-brand-500 dark:to-brand-900"
      >
        <span
          aria-hidden="true"
          className="absolute top-1/2 h-5 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-slate-900 dark:bg-white"
          style={{ left: `${markerPct}%` }}
        />
      </div>
      <div className="mt-2 flex items-baseline justify-between text-sm font-medium text-slate-600 dark:text-slate-300">
        <span data-testid="band-low">{formatCurrency(low, currency)}</span>
        <span className="text-xs font-normal uppercase tracking-wide text-slate-400">
          80% range
        </span>
        <span data-testid="band-high">{formatCurrency(high, currency)}</span>
      </div>
    </div>
  )
}
