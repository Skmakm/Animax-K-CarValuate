import { useState } from 'react'
import { Navigate, useLocation } from 'react-router-dom'
import { useMutation } from '@tanstack/react-query'
import { apiFetch, describeApiError } from '@/lib/api'
import type { ValuationResponse } from '@/lib/types'
import { ResultView } from './ResultView'

export function ValuationResultPage() {
  const location = useLocation()
  const state = location.state as { valuation?: ValuationResponse } | null
  if (!state?.valuation) return <Navigate to="/" replace />
  return <ResultPanel initial={state.valuation} />
}

function ResultPanel({ initial }: { initial: ValuationResponse }) {
  const [result, setResult] = useState(initial)

  const saveMutation = useMutation({
    mutationFn: () =>
      apiFetch<ValuationResponse>('/valuations', {
        method: 'POST',
        body: { car: result.car, save: true },
      }),
    onSuccess: (saved) => setResult(saved),
  })

  return (
    <ResultView
      car={result.car}
      valuation={result.valuation}
      quoteId={result.quote_id}
      onSave={() => saveMutation.mutate()}
      isSaving={saveMutation.isPending}
      saveError={
        saveMutation.isError ? describeApiError(saveMutation.error) : null
      }
    />
  )
}
