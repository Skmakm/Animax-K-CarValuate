import { Link, useLocation, useParams } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { ApiError, apiFetch, describeApiError } from '@/lib/api'
import type { CarInput, Quote, Valuation } from '@/lib/types'
import { cardStyles } from '@/components/ui/styles'
import { useAuth } from '@/features/auth/AuthContext'
import { ResultView } from './ResultView'

export function QuoteDetailPage() {
  const { quoteId } = useParams()
  const { user, isLoading: authLoading } = useAuth()
  const location = useLocation()

  const query = useQuery({
    queryKey: ['quote', quoteId],
    queryFn: () => apiFetch<Quote>(`/valuations/${quoteId}`),
    enabled: user !== null,
    retry: false,
  })

  if (user === null && !authLoading) {
    return (
      <section className="mx-auto max-w-md py-16 text-center">
        <div className={cardStyles}>
          <h1 className="text-xl font-bold">Sign in to view this quote</h1>
          <p className="mt-2 text-sm text-slate-600 dark:text-slate-300">
            Saved valuations are private to your account.
          </p>
          <Link
            to="/login"
            state={{ from: location }}
            className="mt-4 inline-flex items-center justify-center rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-brand-700"
          >
            Sign in
          </Link>
        </div>
      </section>
    )
  }

  if (query.isPending) {
    return (
      <div role="status" aria-label="Loading quote" className="space-y-4">
        <div className="h-8 w-64 animate-pulse rounded-lg bg-slate-200 dark:bg-slate-800" />
        <div className="h-48 animate-pulse rounded-2xl bg-slate-200 dark:bg-slate-800" />
        <div className="h-64 animate-pulse rounded-2xl bg-slate-200 dark:bg-slate-800" />
      </div>
    )
  }

  if (query.isError) {
    const notFound =
      query.error instanceof ApiError && query.error.status === 404
    return (
      <section className="mx-auto max-w-md py-16 text-center">
        <div className={cardStyles}>
          <h1 className="text-xl font-bold">
            {notFound ? 'Quote not found' : 'Something went wrong'}
          </h1>
          <p className="mt-2 text-sm text-slate-600 dark:text-slate-300">
            {notFound
              ? 'This quote does not exist or does not belong to your account.'
              : describeApiError(query.error)}
          </p>
          <Link
            to="/dashboard"
            className="mt-4 inline-flex items-center justify-center rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-brand-700"
          >
            Back to dashboard
          </Link>
        </div>
      </section>
    )
  }

  const quote = query.data
  const car: CarInput = {
    make: quote.make,
    model: quote.model,
    year: quote.year,
    mileage: quote.mileage,
    fuel_type: quote.fuel_type,
    transmission: quote.transmission,
    body_type: quote.body_type,
    engine_capacity: quote.engine_capacity,
    owner_count: quote.owner_count,
  }
  const valuation: Valuation = {
    price: quote.predicted_price,
    price_low: quote.price_low,
    price_high: quote.price_high,
    currency: quote.currency,
    model_version: quote.model_version,
    attributions: [],
  }

  return <ResultView car={car} valuation={valuation} quoteId={quote.id} />
}
