import { lazy } from 'react'
import { Route, Routes } from 'react-router-dom'
import { Layout } from '@/components/Layout'
import { NotFoundPage } from '@/components/NotFoundPage'
import { AuthGuard } from '@/features/auth/AuthGuard'
import { LandingPage } from '@/features/landing/LandingPage'

// The landing page ships in the main bundle (first paint); every other route
// is split into its own chunk and fetched on navigation. The result views pull
// in recharts, so keeping them lazy keeps the charting library off the
// critical path.
const LoginPage = lazy(() =>
  import('@/features/auth/LoginPage').then((m) => ({ default: m.LoginPage })),
)
const RegisterPage = lazy(() =>
  import('@/features/auth/RegisterPage').then((m) => ({
    default: m.RegisterPage,
  })),
)
const DashboardPage = lazy(() =>
  import('@/features/dashboard/DashboardPage').then((m) => ({
    default: m.DashboardPage,
  })),
)
const ValuationResultPage = lazy(() =>
  import('@/features/valuation/ValuationResultPage').then((m) => ({
    default: m.ValuationResultPage,
  })),
)
const QuoteDetailPage = lazy(() =>
  import('@/features/valuation/QuoteDetailPage').then((m) => ({
    default: m.QuoteDetailPage,
  })),
)

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<LandingPage />} />
        <Route path="/login" element={<LoginPage />} />
        <Route path="/register" element={<RegisterPage />} />
        <Route path="/valuation/result" element={<ValuationResultPage />} />
        <Route path="/valuation/:quoteId" element={<QuoteDetailPage />} />
        <Route
          path="/dashboard"
          element={
            <AuthGuard>
              <DashboardPage />
            </AuthGuard>
          }
        />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  )
}
