import { describe, expect, it } from 'vitest'
import userEvent from '@testing-library/user-event'
import { screen } from '@testing-library/react'
import App from '@/App'
import { setRefreshToken } from '@/lib/api'
import { quotesFixture } from './fixtures'
import { renderWithProviders } from './utils'

function carText(index: number): string {
  const quote = quotesFixture[index]
  return `${quote.year} ${quote.make} ${quote.model}`
}

describe('dashboard', () => {
  it('renders the first page of quotes with a load-more control', async () => {
    setRefreshToken('refresh-token-1')
    renderWithProviders(<App />, ['/dashboard'])

    expect(await screen.findAllByText(carText(0))).not.toHaveLength(0)
    expect(screen.getAllByText(carText(9))).not.toHaveLength(0)
    expect(screen.queryByText(carText(10))).not.toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: 'Load more' }),
    ).toBeInTheDocument()
  })

  it('loads the next page when Load more is clicked', async () => {
    const user = userEvent.setup()
    setRefreshToken('refresh-token-1')
    renderWithProviders(<App />, ['/dashboard'])

    await screen.findAllByText(carText(0))
    await user.click(screen.getByRole('button', { name: 'Load more' }))

    expect(await screen.findAllByText(carText(14))).not.toHaveLength(0)
    expect(
      screen.queryByRole('button', { name: 'Load more' }),
    ).not.toBeInTheDocument()
    expect(screen.getByText('Showing all 15 of 15')).toBeInTheDocument()
  })
})
