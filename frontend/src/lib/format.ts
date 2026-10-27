export function formatCurrency(value: number, currency = 'USD'): string {
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency,
    maximumFractionDigits: 0,
  }).format(value)
}

export function formatDate(iso: string): string {
  return new Date(iso).toLocaleDateString('en-US', {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  })
}

export function formatKm(value: number): string {
  return `${new Intl.NumberFormat('en-US').format(value)} km`
}

export function formatPercent(value: number): string {
  return `${value.toFixed(1)}%`
}
