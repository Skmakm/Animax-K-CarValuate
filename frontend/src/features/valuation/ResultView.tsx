import { Link } from 'react-router-dom'
import { formatMiles } from '@/lib/format'
import type { CarInput, Valuation } from '@/lib/types'
import { Button } from '@/components/ui/Button'
import { cardStyles, chipStyles } from '@/components/ui/styles'
import { useAuth } from '@/features/auth/AuthContext'
import { AnimatedPrice } from './AnimatedPrice'
import { AttributionChart } from './AttributionChart'
import { ConfidenceBand } from './ConfidenceBand'

interface ResultViewProps {
  car: CarInput
  valuation: Valuation
  quoteId: number | null
  onSave?: () => void
  isSaving?: boolean
  saveError?: string | null
}

export function ResultView({
  car,
  valuation,
  quoteId,
  onSave,
  isSaving = false,
  saveError = null,
}: ResultViewProps) {
  const { user } = useAuth()

  const details: Array<{ label: string; value: string }> = [
    { label: 'Odometer', value: formatMiles(car.mileage) },
    { label: 'Fuel', value: car.fuel_type },
    { label: 'Gearbox', value: car.transmission },
    { label: 'Body style', value: car.body_type },
    { label: 'Engine', value: `${car.engine_capacity} L` },
    { label: 'Owners', value: String(car.owner_count) },
  ]

  return (
    <section aria-label="Valuation result">
      <div className="mb-6 flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-sm font-semibold uppercase tracking-wide text-brand-600 dark:text-brand-400">
            Your estimate
          </p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight sm:text-3xl">
            {car.year} {car.make} {car.model}
          </h1>
        </div>
        <div className="flex flex-wrap gap-2">
          <span className={chipStyles} data-testid="chip-currency">
            {valuation.currency}
          </span>
          <span className={chipStyles} data-testid="chip-model">
            Model {valuation.model_version}
          </span>
          {quoteId !== null ? (
            <span
              className="inline-flex items-center rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 dark:border-emerald-800 dark:bg-emerald-950 dark:text-emerald-300"
              data-testid="chip-saved"
            >
              Saved #{quoteId}
            </span>
          ) : null}
        </div>
      </div>

      <div className={cardStyles}>
        <h2 className="text-sm font-medium text-slate-500 dark:text-slate-400">
          Estimated market value
        </h2>
        <AnimatedPrice
          value={valuation.price}
          currency={valuation.currency}
          className="mt-1 block text-4xl font-extrabold tracking-tight text-slate-900 dark:text-white sm:text-5xl"
        />
        <div className="mt-8">
          <h3 className="text-sm font-semibold text-slate-700 dark:text-slate-200">
            Confidence range
          </h3>
          <div className="mt-3">
            <ConfidenceBand
              low={valuation.price_low}
              high={valuation.price_high}
              price={valuation.price}
              currency={valuation.currency}
            />
          </div>
        </div>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <div className={cardStyles}>
          <h2 className="text-lg font-semibold">Car details</h2>
          <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3">
            {details.map((detail) => (
              <div key={detail.label}>
                <dt className="text-xs uppercase tracking-wide text-slate-400">
                  {detail.label}
                </dt>
                <dd className="mt-0.5 text-sm font-medium text-slate-800 dark:text-slate-100">
                  {detail.value}
                </dd>
              </div>
            ))}
          </dl>
        </div>
        {valuation.attributions.length > 0 ? (
          <div className={cardStyles}>
            <h2 className="text-lg font-semibold">What drives this price</h2>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
              Share of the estimate influenced by each feature.
            </p>
            <div className="mt-4">
              <AttributionChart attributions={valuation.attributions} />
            </div>
          </div>
        ) : null}
      </div>

      <div className="mt-6 flex flex-wrap items-center gap-3">
        {user !== null && quoteId === null && onSave ? (
          <Button onClick={onSave} isLoading={isSaving}>
            Save quote
          </Button>
        ) : null}
        {saveError ? (
          <p role="alert" className="text-sm text-red-600 dark:text-red-400">
            {saveError}
          </p>
        ) : null}
        <Link
          to="/"
          className="inline-flex items-center justify-center rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-800 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:hover:bg-slate-800"
        >
          Value another car
        </Link>
        {user !== null ? (
          <Link
            to="/dashboard"
            className="inline-flex items-center justify-center rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-800 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:hover:bg-slate-800"
          >
            View dashboard
          </Link>
        ) : null}
      </div>
    </section>
  )
}
