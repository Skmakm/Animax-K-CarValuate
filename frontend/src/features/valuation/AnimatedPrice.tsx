import { useEffect, useRef, useState } from 'react'
import { formatCurrency } from '@/lib/format'

const DURATION_MS = 800

function easeOutCubic(t: number): number {
  return 1 - Math.pow(1 - t, 3)
}

function prefersReducedMotion(): boolean {
  return (
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  )
}

interface AnimatedPriceProps {
  value: number
  currency?: string
  className?: string
}

export function AnimatedPrice({
  value,
  currency = 'USD',
  className,
}: AnimatedPriceProps) {
  const [animatedValue, setAnimatedValue] = useState(0)
  const [isReducedMotion] = useState(() => prefersReducedMotion())
  const fromRef = useRef(0)

  useEffect(() => {
    if (!Number.isFinite(value) || isReducedMotion) {
      fromRef.current = Number.isFinite(value) ? value : 0
      return
    }

    const from = fromRef.current
    let lastValue = from
    let frame = 0
    const start = performance.now()
    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / DURATION_MS)
      lastValue = from + (value - from) * easeOutCubic(progress)
      setAnimatedValue(lastValue)
      if (progress < 1) frame = requestAnimationFrame(tick)
      else fromRef.current = value
    }
    frame = requestAnimationFrame(tick)
    return () => {
      cancelAnimationFrame(frame)
      fromRef.current = lastValue
    }
  }, [value, isReducedMotion])

  if (isReducedMotion && Number.isFinite(value)) {
    return (
      <span className={className} data-testid="animated-price">
        {formatCurrency(value, currency)}
      </span>
    )
  }

  return (
    <span className={className} data-testid="animated-price">
      {formatCurrency(animatedValue, currency)}
    </span>
  )
}
