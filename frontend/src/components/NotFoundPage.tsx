import { Link } from 'react-router-dom'
import { buttonStyles } from '@/components/ui/styles'

export function NotFoundPage() {
  return (
    <section className="py-20 text-center">
      <p className="text-sm font-semibold uppercase tracking-wide text-brand-600 dark:text-brand-400">
        404
      </p>
      <h1 className="mt-2 text-3xl font-bold tracking-tight">Page not found</h1>
      <p className="mx-auto mt-3 max-w-md text-sm text-slate-600 dark:text-slate-300">
        The page you are looking for does not exist or has been moved.
      </p>
      <Link to="/" className={`${buttonStyles('primary', 'lg')} mt-8`}>
        Back to home
      </Link>
    </section>
  )
}
