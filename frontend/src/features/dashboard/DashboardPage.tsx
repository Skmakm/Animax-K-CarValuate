import { Link, useNavigate } from 'react-router-dom'
import { useInfiniteQuery } from '@tanstack/react-query'
import { apiFetch, describeApiError } from '@/lib/api'
import type { HistoryResponse, Quote } from '@/lib/types'
import { formatCurrency, formatDate, formatMiles } from '@/lib/format'
import { Button } from '@/components/ui/Button'
import { cardStyles } from '@/components/ui/styles'

const PAGE_SIZE = 10

function carLabel(quote: Quote): string {
  return `${quote.year} ${quote.make} ${quote.model}`
}

function rangeLabel(quote: Quote): string {
  return `${formatCurrency(quote.price_low, quote.currency)} – ${formatCurrency(quote.price_high, quote.currency)}`
}

function HistorySkeleton() {
  return (
    <div role="status" aria-label="Loading history" className="space-y-3">
      {Array.from({ length: 5 }, (_, index) => (
        <div
          key={index}
          className="h-16 animate-pulse rounded-xl bg-slate-200 dark:bg-slate-800"
        />
      ))}
    </div>
  )
}

export function DashboardPage() {
  const navigate = useNavigate()

  const query = useInfiniteQuery({
    queryKey: ['history'],
    initialPageParam: 0,
    queryFn: ({ pageParam }) =>
      apiFetch<HistoryResponse>(
        `/valuations/history?limit=${PAGE_SIZE}&offset=${pageParam}`,
      ),
    getNextPageParam: (lastPage) =>
      lastPage.offset + lastPage.items.length < lastPage.total
        ? lastPage.offset + lastPage.items.length
        : undefined,
  })

  const quotes = query.data?.pages.flatMap((page) => page.items) ?? []
  const total = query.data?.pages[0]?.total ?? 0

  return (
    <section aria-labelledby="dashboard-heading">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-2">
        <div>
          <h1
            id="dashboard-heading"
            className="text-2xl font-bold tracking-tight sm:text-3xl"
          >
            Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
            Your saved valuations{total > 0 ? ` (${total})` : ''}.
          </p>
        </div>
        <Link
          to="/"
          className="inline-flex items-center justify-center rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-brand-700"
        >
          Value a car
        </Link>
      </div>

      {query.isPending ? (
        <HistorySkeleton />
      ) : query.isError ? (
        <div className={cardStyles}>
          <p role="alert" className="text-sm text-red-600 dark:text-red-400">
            {describeApiError(query.error)}
          </p>
          <Button
            variant="secondary"
            className="mt-4"
            onClick={() => query.refetch()}
          >
            Try again
          </Button>
        </div>
      ) : quotes.length === 0 ? (
        <div className={`${cardStyles} py-16 text-center`}>
          <h2 className="text-lg font-semibold">No saved valuations yet</h2>
          <p className="mt-2 text-sm text-slate-600 dark:text-slate-300">
            Value a car and save the quote to see it here.
          </p>
          <Link
            to="/"
            className="mt-6 inline-flex items-center justify-center rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white transition-colors hover:bg-brand-700"
          >
            Value your first car
          </Link>
        </div>
      ) : (
        <>
          <div className="hidden overflow-hidden rounded-2xl border border-slate-200 dark:border-slate-800 sm:block">
            <table className="w-full text-left text-sm">
              <caption className="sr-only">Your saved valuations</caption>
              <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-500 dark:bg-slate-900 dark:text-slate-400">
                <tr>
                  <th scope="col" className="px-4 py-3 font-medium">
                    Date
                  </th>
                  <th scope="col" className="px-4 py-3 font-medium">
                    Car
                  </th>
                  <th scope="col" className="px-4 py-3 font-medium">
                    Mileage
                  </th>
                  <th scope="col" className="px-4 py-3 font-medium">
                    Estimate
                  </th>
                  <th scope="col" className="px-4 py-3 font-medium">
                    Range
                  </th>
                  <th scope="col" className="px-4 py-3 font-medium">
                    Model
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white dark:divide-slate-800 dark:bg-slate-900">
                {quotes.map((quote) => (
                  <tr
                    key={quote.id}
                    tabIndex={0}
                    onClick={() => navigate(`/valuation/${quote.id}`)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter')
                        navigate(`/valuation/${quote.id}`)
                    }}
                    className="cursor-pointer transition-colors hover:bg-slate-50 focus:bg-slate-50 dark:hover:bg-slate-800/60 dark:focus:bg-slate-800/60"
                  >
                    <td className="px-4 py-3 text-slate-500 dark:text-slate-400">
                      {formatDate(quote.created_at)}
                    </td>
                    <td className="px-4 py-3 font-medium text-slate-900 dark:text-slate-100">
                      <Link
                        to={`/valuation/${quote.id}`}
                        className="hover:underline"
                      >
                        {carLabel(quote)}
                      </Link>
                    </td>
                    <td className="px-4 py-3 text-slate-500 dark:text-slate-400">
                      {formatMiles(quote.mileage)}
                    </td>
                    <td className="px-4 py-3 font-semibold text-slate-900 dark:text-slate-100">
                      {formatCurrency(quote.predicted_price, quote.currency)}
                    </td>
                    <td className="px-4 py-3 text-slate-500 dark:text-slate-400">
                      {rangeLabel(quote)}
                    </td>
                    <td className="px-4 py-3 text-slate-400">
                      {quote.model_version}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <ul className="space-y-3 sm:hidden">
            {quotes.map((quote) => (
              <li key={quote.id}>
                <Link
                  to={`/valuation/${quote.id}`}
                  className={`${cardStyles} block p-4 transition-colors hover:border-brand-300 dark:hover:border-brand-700`}
                >
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="font-semibold text-slate-900 dark:text-slate-100">
                      {carLabel(quote)}
                    </span>
                    <span className="text-xs text-slate-400">
                      {formatDate(quote.created_at)}
                    </span>
                  </div>
                  <div className="mt-2 flex items-baseline justify-between gap-2">
                    <span className="text-lg font-bold text-brand-700 dark:text-brand-300">
                      {formatCurrency(quote.predicted_price, quote.currency)}
                    </span>
                    <span className="text-xs text-slate-500 dark:text-slate-400">
                      {rangeLabel(quote)}
                    </span>
                  </div>
                  <div className="mt-2 text-xs text-slate-500 dark:text-slate-400">
                    {formatMiles(quote.mileage)} · {quote.model_version}
                  </div>
                </Link>
              </li>
            ))}
          </ul>

          {query.hasNextPage ? (
            <div className="mt-6 text-center">
              <Button
                variant="secondary"
                onClick={() => query.fetchNextPage()}
                isLoading={query.isFetchingNextPage}
              >
                Load more
              </Button>
            </div>
          ) : (
            <p className="mt-6 text-center text-xs text-slate-400">
              Showing all {quotes.length} of {total}
            </p>
          )}
        </>
      )}
    </section>
  )
}
