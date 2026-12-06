import { describe, expect, it } from 'vitest'
import userEvent from '@testing-library/user-event'
import { HttpResponse, http } from 'msw'
import { screen } from '@testing-library/react'
import App from '@/App'
import { getAccessToken, getRefreshToken } from '@/lib/api'
import { testPassword, testUser } from './fixtures'
import { server } from './server'
import { renderWithProviders } from './utils'

async function signIn(user: ReturnType<typeof userEvent.setup>) {
  await user.type(await screen.findByLabelText('Email'), testUser.email)
  await user.type(screen.getByLabelText('Password'), testPassword)
  await user.click(screen.getByRole('button', { name: 'Sign in' }))
  expect(await screen.findByTestId('header-user-name')).toHaveTextContent(
    testUser.name,
  )
}

describe('logout', () => {
  it('tells the server, then clears the local session', async () => {
    const user = userEvent.setup()
    renderWithProviders(<App />, ['/login'])
    await signIn(user)

    let logoutRequest: Request | undefined
    server.events.on('request:start', ({ request }) => {
      if (request.url.includes('/auth/logout')) logoutRequest = request
    })

    await user.click(screen.getByRole('button', { name: 'Sign out' }))

    expect(
      await screen.findByRole('link', { name: 'Sign in' }),
    ).toBeInTheDocument()
    expect(screen.queryByTestId('header-user-name')).not.toBeInTheDocument()
    expect(getAccessToken()).toBeNull()
    expect(getRefreshToken()).toBeNull()
    await waitForRequest(() => logoutRequest)
    expect(logoutRequest?.method).toBe('POST')
    expect(logoutRequest?.headers.get('authorization')).toBe(
      'Bearer access-token-1',
    )
  })

  it('still signs the user out when the server is unreachable', async () => {
    server.use(http.post('*/api/v1/auth/logout', () => HttpResponse.error()))
    const user = userEvent.setup()
    renderWithProviders(<App />, ['/login'])
    await signIn(user)

    await user.click(screen.getByRole('button', { name: 'Sign out' }))

    expect(
      await screen.findByRole('link', { name: 'Sign in' }),
    ).toBeInTheDocument()
    expect(getAccessToken()).toBeNull()
    expect(getRefreshToken()).toBeNull()
  })
})

async function waitForRequest(read: () => Request | undefined) {
  for (let attempt = 0; attempt < 50; attempt += 1) {
    const request = read()
    if (request !== undefined) return request
    await new Promise((resolve) => setTimeout(resolve, 10))
  }
  throw new Error('logout request was not sent')
}
