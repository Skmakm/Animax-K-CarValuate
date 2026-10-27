import { Link, NavLink } from 'react-router-dom'
import { buttonStyles } from '@/components/ui/styles'
import { useAuth } from '@/features/auth/AuthContext'
import { Button } from '@/components/ui/Button'
import { ThemeToggle } from './ThemeToggle'

function navLinkClass({ isActive }: { isActive: boolean }): string {
  return [
    'rounded-lg px-2.5 py-1.5 text-sm font-medium transition-colors sm:px-3',
    isActive
      ? 'text-brand-700 dark:text-brand-300'
      : 'text-slate-600 hover:text-slate-900 dark:text-slate-300 dark:hover:text-white',
  ].join(' ')
}

function LogoMark() {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 32 32"
      className="h-8 w-8 text-brand-600 dark:text-brand-400"
    >
      <circle
        cx="16"
        cy="16"
        r="14"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.5"
      />
      <path
        d="M9 19a7 7 0 0 1 14 0"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.5"
        strokeLinecap="round"
      />
      <path
        d="M16 19 21 11"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.5"
        strokeLinecap="round"
      />
    </svg>
  )
}

export function Header() {
  const { user, logout } = useAuth()

  return (
    <header className="sticky top-0 z-40 border-b border-slate-200 bg-white/90 backdrop-blur dark:border-slate-800 dark:bg-slate-950/90">
      <div className="mx-auto flex h-16 w-full max-w-6xl items-center justify-between gap-2 px-4">
        <Link
          to="/"
          className="flex items-center gap-2 text-lg font-bold tracking-tight text-slate-900 dark:text-white"
        >
          <LogoMark />
          <span>CarValuate</span>
        </Link>
        <nav aria-label="Main" className="flex items-center gap-1 sm:gap-2">
          <NavLink
            to={{ pathname: '/', hash: '#valuation-form' }}
            className={navLinkClass}
          >
            Value a Car
          </NavLink>
          <NavLink to="/dashboard" className={navLinkClass}>
            Dashboard
          </NavLink>
          <ThemeToggle />
          {user !== null ? (
            <div className="ml-1 flex items-center gap-2">
              <span
                data-testid="header-user-name"
                className="hidden max-w-32 truncate text-sm font-medium text-slate-700 dark:text-slate-200 sm:inline"
                title={user.name}
              >
                {user.name}
              </span>
              <Button variant="secondary" size="sm" onClick={logout}>
                Sign out
              </Button>
            </div>
          ) : (
            <NavLink to="/login" className={buttonStyles('primary', 'sm')}>
              Sign in
            </NavLink>
          )}
        </nav>
      </div>
    </header>
  )
}
