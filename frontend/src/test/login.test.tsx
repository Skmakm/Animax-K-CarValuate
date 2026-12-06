import { describe, expect, it } from 'vitest'
import userEvent from '@testing-library/user-event'
import { screen } from '@testing-library/react'
import App from '@/App'
import { quotesFixture, testPassword, testUser } from './fixtures'
import { renderWithProviders } from './utils'

async function signIn(
  user: ReturnType<typeof userEvent.setup>,
  password: string,
) {
  await user.type(await screen.findByLabelText('Email'), testUser.email)
  await user.type(screen.getByLabelText('Password'), password)
  await user.click(screen.getByRole('button', { name: 'Sign in' }))
}

describe('login page', () => {
  it('surfaces a friendly error for invalid credentials', async () => {
    const user = userEvent.setup()
    renderWithProviders(<App />, ['/login'])

    await signIn(user, 'wrong-password')

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'Invalid email or password.',
    )
    expect(
      screen.queryByRole('heading', { name: 'Dashboard' }),
    ).not.toBeInTheDocument()
  })

  it('signs in successfully and navigates to the dashboard', async () => {
    const user = userEvent.setup()
    renderWithProviders(<App />, ['/login'])

    await signIn(user, testPassword)

    expect(
      await screen.findByRole('heading', { name: 'Dashboard' }),
    ).toBeInTheDocument()
    const firstQuote = quotesFixture[0]
    expect(
      await screen.findAllByText(
        `${firstQuote.year} ${firstQuote.make} ${firstQuote.model}`,
      ),
    ).not.toHaveLength(0)
    expect(await screen.findByTestId('header-user-name')).toHaveTextContent(
      testUser.name,
    )
  })

  it('shows inline validation errors for an invalid email', async () => {
    const user = userEvent.setup()
    renderWithProviders(<App />, ['/login'])

    await user.type(await screen.findByLabelText('Email'), 'not-an-email')
    await user.type(screen.getByLabelText('Password'), 'password123')
    await user.click(screen.getByRole('button', { name: 'Sign in' }))

    expect(
      await screen.findByText('Enter a valid email address'),
    ).toBeInTheDocument()
  })
})
