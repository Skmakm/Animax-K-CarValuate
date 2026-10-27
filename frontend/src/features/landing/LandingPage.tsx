import { useEffect } from 'react'
import { useLocation } from 'react-router-dom'
import { cardStyles } from '@/components/ui/styles'
import { buttonStyles } from '@/components/ui/styles'
import { ValuationForm } from '@/features/valuation/ValuationForm'

const HOW_IT_WORKS = [
  {
    title: 'Tell us about your car',
    description:
      'Pick your make and model, then share a few key details like mileage and engine size.',
  },
  {
    title: 'We score it instantly',
    description:
      'Our pricing model compares your car against market patterns in real time.',
  },
  {
    title: 'Review your estimate',
    description:
      'See a transparent price range and exactly which features move the needle.',
  },
]

const FEATURES = [
  {
    title: 'Confidence range',
    description:
      'Every estimate ships with a low-to-high band, so you know how much the market can swing.',
  },
  {
    title: 'Feature attributions',
    description:
      'Understand what drives the price — mileage, age, engine and more, ranked by impact.',
  },
  {
    title: 'Quote history',
    description:
      'Create a free account to save quotes and revisit them any time from your dashboard.',
  },
]

export function LandingPage() {
  const location = useLocation()

  useEffect(() => {
    if (location.hash !== '') {
      document
        .querySelector(location.hash)
        ?.scrollIntoView({ behavior: 'smooth' })
    }
  }, [location.hash])

  return (
    <>
      <section className="py-14 text-center sm:py-20">
        <p className="inline-flex items-center rounded-full border border-brand-200 bg-brand-50 px-3 py-1 text-xs font-semibold uppercase tracking-wide text-brand-700 dark:border-brand-900 dark:bg-brand-950 dark:text-brand-300">
          Instant · Transparent · Free
        </p>
        <h1 className="mx-auto mt-5 max-w-3xl text-4xl font-extrabold tracking-tight text-slate-900 dark:text-white sm:text-5xl">
          Know what your car is worth — in seconds
        </h1>
        <p className="mx-auto mt-4 max-w-2xl text-lg text-slate-600 dark:text-slate-300">
          Get an instant estimate with a clear confidence range, and see exactly
          which features move the price. No account needed.
        </p>
        <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
          <a href="#valuation-form" className={buttonStyles('primary', 'lg')}>
            Value your car
          </a>
          <a href="#how-it-works" className={buttonStyles('secondary', 'lg')}>
            How it works
          </a>
        </div>
      </section>

      <section
        id="how-it-works"
        aria-labelledby="how-it-works-heading"
        className="py-10"
      >
        <h2
          id="how-it-works-heading"
          className="text-center text-2xl font-bold tracking-tight sm:text-3xl"
        >
          How it works
        </h2>
        <ol className="mt-8 grid gap-6 sm:grid-cols-3">
          {HOW_IT_WORKS.map((step, index) => (
            <li key={step.title} className={cardStyles}>
              <span
                aria-hidden="true"
                className="flex h-9 w-9 items-center justify-center rounded-full bg-brand-600 text-sm font-bold text-white"
              >
                {index + 1}
              </span>
              <h3 className="mt-4 font-semibold text-slate-900 dark:text-slate-100">
                {step.title}
              </h3>
              <p className="mt-2 text-sm text-slate-600 dark:text-slate-300">
                {step.description}
              </p>
            </li>
          ))}
        </ol>
      </section>

      <section aria-labelledby="features-heading" className="py-10">
        <h2 id="features-heading" className="sr-only">
          Features
        </h2>
        <div className="grid gap-6 sm:grid-cols-3">
          {FEATURES.map((feature) => (
            <div key={feature.title} className={cardStyles}>
              <h3 className="font-semibold text-slate-900 dark:text-slate-100">
                {feature.title}
              </h3>
              <p className="mt-2 text-sm text-slate-600 dark:text-slate-300">
                {feature.description}
              </p>
            </div>
          ))}
        </div>
      </section>

      <section
        id="valuation-form"
        aria-labelledby="valuation-form-heading"
        className="scroll-mt-24 py-10"
      >
        <div className={cardStyles}>
          <h2
            id="valuation-form-heading"
            className="text-2xl font-bold tracking-tight"
          >
            Value your car
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
            Fill in the details below to get your instant estimate.
          </p>
          <div className="mt-6">
            <ValuationForm />
          </div>
        </div>
      </section>
    </>
  )
}
