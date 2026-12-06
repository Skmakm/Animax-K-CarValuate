import { Suspense } from 'react'
import { Outlet } from 'react-router-dom'
import { Footer } from './Footer'
import { Header } from './Header'
import { ServerWakeNotice } from './ServerWakeNotice'

export function Layout() {
  return (
    <div className="flex min-h-screen flex-col">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-brand-600 focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-white"
      >
        Skip to content
      </a>
      <Header />
      <ServerWakeNotice />
      <main
        id="main-content"
        className="mx-auto w-full max-w-6xl flex-1 px-4 py-8"
      >
        <Suspense
          fallback={
            <p
              role="status"
              className="py-16 text-center text-sm text-slate-500"
            >
              Loading…
            </p>
          }
        >
          <Outlet />
        </Suspense>
      </main>
      <Footer />
    </div>
  )
}
