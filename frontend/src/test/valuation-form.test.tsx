import { describe, expect, it } from 'vitest'
import userEvent from '@testing-library/user-event'
import { screen } from '@testing-library/react'
import App from '@/App'
import { server } from './server'
import { renderWithProviders } from './utils'

function trackValuationRequests(): {
  valuationPosts: () => number
  stop: () => void
} {
  let count = 0
  const listener = ({ request }: { request: Request }) => {
    if (request.method === 'POST' && request.url.includes('/api/v1/valuations'))
      count += 1
  }
  server.events.on('request:start', listener)
  return {
    valuationPosts: () => count,
    stop: () => server.events.removeListener('request:start', listener),
  }
}

async function fillValidForm(user: ReturnType<typeof userEvent.setup>) {
  await user.selectOptions(screen.getByLabelText('Make'), 'Toyota')
  await user.selectOptions(screen.getByLabelText('Model'), 'Corolla')
  await user.type(screen.getByLabelText('Year'), '2019')
  await user.type(screen.getByLabelText('Mileage (km)'), '65000')
  await user.type(screen.getByLabelText('Engine (L)'), '1.8')
  await user.type(screen.getByLabelText('Owners'), '1')
  await user.selectOptions(screen.getByLabelText('Fuel type'), 'Petrol')
  await user.selectOptions(screen.getByLabelText('Transmission'), 'Automatic')
  await user.selectOptions(screen.getByLabelText('Body type'), 'Sedan')
}

describe('valuation form', () => {
  it('shows an inline error for an invalid year and does not submit', async () => {
    const user = userEvent.setup()
    const tracker = trackValuationRequests()
    renderWithProviders(<App />, ['/'])

    await fillValidForm(user)
    await user.clear(screen.getByLabelText('Year'))
    await user.type(screen.getByLabelText('Year'), '1899')

    await user.click(screen.getByRole('button', { name: 'Get my estimate' }))

    expect(
      await screen.findByText('Year must be between 1950 and 2027'),
    ).toBeInTheDocument()
    expect(tracker.valuationPosts()).toBe(0)
    expect(screen.queryByText('Estimated market value')).not.toBeInTheDocument()
    tracker.stop()
  })

  it('submits a valid car and renders the valuation result', async () => {
    const user = userEvent.setup()
    const tracker = trackValuationRequests()
    renderWithProviders(<App />, ['/'])

    await fillValidForm(user)
    await user.click(screen.getByRole('button', { name: 'Get my estimate' }))

    expect(
      await screen.findByText('2019 Toyota Corolla', {}, { timeout: 2000 }),
    ).toBeInTheDocument()
    expect(
      await screen.findByText('$18,450', {}, { timeout: 2000 }),
    ).toBeInTheDocument()
    expect(tracker.valuationPosts()).toBe(1)
    tracker.stop()
  })
})
