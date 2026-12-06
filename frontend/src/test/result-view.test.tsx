import { describe, expect, it } from 'vitest'
import { axisTicks } from '@/lib/chart'
import { screen } from '@testing-library/react'
import { ResultView } from '@/features/valuation/ResultView'
import { carFixture, valuationFixture } from './fixtures'
import { renderWithProviders } from './utils'

describe('result view', () => {
  it('renders the animated price, confidence band, chips, and attributions', async () => {
    renderWithProviders(
      <ResultView
        car={carFixture}
        valuation={valuationFixture}
        quoteId={null}
      />,
      ['/'],
    )

    expect(
      await screen.findByText('$18,450', {}, { timeout: 2000 }),
    ).toBeInTheDocument()
    expect(screen.getByText('$16,995')).toBeInTheDocument()
    expect(screen.getByText('$20,100')).toBeInTheDocument()
    expect(screen.getByText('Model v2.3.1')).toBeInTheDocument()
    expect(screen.getByText('USD')).toBeInTheDocument()
    expect(screen.getByText('Mileage')).toBeInTheDocument()
    expect(screen.getByText('Engine Capacity')).toBeInTheDocument()
    expect(
      screen.getByRole('link', { name: 'Value another car' }),
    ).toBeInTheDocument()
    expect(screen.queryByTestId('chip-saved')).not.toBeInTheDocument()
  })

  it('shows the saved chip and hides the save button for persisted quotes', async () => {
    renderWithProviders(
      <ResultView car={carFixture} valuation={valuationFixture} quoteId={42} />,
      ['/'],
    )

    expect(await screen.findByText('Saved #42')).toBeInTheDocument()
    expect(
      screen.queryByRole('button', { name: 'Save quote' }),
    ).not.toBeInTheDocument()
  })
})

describe('attribution chart axis', () => {
  it('rounds the axis up to tidy, evenly spaced ticks', () => {
    expect(axisTicks(54.3)).toEqual([0, 20, 40, 60])
    expect(axisTicks(49)).toEqual([0, 10, 20, 30, 40, 50])
    expect(axisTicks(30)).toEqual([0, 10, 20, 30])
    expect(axisTicks(0)).toEqual([0, 10])
  })
})
