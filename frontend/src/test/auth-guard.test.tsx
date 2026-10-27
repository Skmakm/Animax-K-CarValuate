import { describe, expect, it } from 'vitest'
import userEvent from '@testing-library/user-event'
import { screen } from '@testing-library/react'
import App from '@/App'
import { testPassword, testUser } from './fixtures'
import { renderWithProviders } from './utils'

describe('auth guard', () => {
  it('redirects unauthenticated visitors from /dashboard to the login page', async () => {
    renderWithProviders(<App />, ['/dashboard'])

    expect(
      await screen.findByRole('heading', { name: 'Sign in' }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole('heading', { name: 'Dashboard' }),
    ).not.toBeInTheDocument()
  })

  it('returns the user to the guarded page after signing in', async () => {
    const user = userEvent.setup()
    renderWithProviders(<App />, ['/dashboard'])

    expect(await screen.findByRole('heading', { name: 'Sign in' }))

    await user.type(screen.getByLabelText('Email'), testUser.email)
    await user.type(screen.getByLabelText('Password'), testPassword)
    await user.click(screen.getByRole('button', { name: 'Sign in' }))

    expect(
      await screen.findByRole('heading', { name: 'Dashboard' }),
    ).toBeInTheDocument()
  })
})
