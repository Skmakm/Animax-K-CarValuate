import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { HttpResponse, delay, http } from 'msw'
import { act, render, screen } from '@testing-library/react'
import { ApiError, apiFetch } from '@/lib/api'
import { networkTiming, onServerSlowChange } from '@/lib/serverStatus'
import { ServerWakeNotice } from '@/components/ServerWakeNotice'
import { server } from './server'

const defaults = { ...networkTiming }

beforeEach(() => {
  networkTiming.slowAfterMs = 30
  networkTiming.retryDelaysMs = [1, 1]
})

afterEach(() => {
  Object.assign(networkTiming, defaults)
})

describe('network resilience', () => {
  it('retries a GET after a network failure', async () => {
    let calls = 0
    server.use(
      http.get('*/api/v1/ping', () => {
        calls += 1
        return calls === 1
          ? HttpResponse.error()
          : HttpResponse.json({ ok: true })
      }),
    )

    await expect(apiFetch('/ping', { auth: false })).resolves.toEqual({
      ok: true,
    })
    expect(calls).toBe(2)
  })

  it('retries a GET while the host returns 503 during a restart', async () => {
    let calls = 0
    server.use(
      http.get('*/api/v1/ping', () => {
        calls += 1
        return calls < 3
          ? new HttpResponse(null, { status: 503 })
          : HttpResponse.json({ ok: true })
      }),
    )

    await expect(apiFetch('/ping', { auth: false })).resolves.toEqual({
      ok: true,
    })
    expect(calls).toBe(3)
  })

  it('never re-sends a POST, which might already have been applied', async () => {
    let calls = 0
    server.use(
      http.post('*/api/v1/ping', () => {
        calls += 1
        return HttpResponse.error()
      }),
    )

    const error = await apiFetch('/ping', {
      method: 'POST',
      body: {},
      auth: false,
    }).catch((caught: unknown) => caught)
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).status).toBe(0)
    expect(calls).toBe(1)
  })

  it('flags a slow request as the server waking up, then clears it', async () => {
    server.use(
      http.get('*/api/v1/ping', async () => {
        await delay(120)
        return HttpResponse.json({ ok: true })
      }),
    )
    const states: boolean[] = []
    const stop = onServerSlowChange((slow) => states.push(slow))

    await apiFetch('/ping', { auth: false })
    stop()
    expect(states).toEqual([true, false])
  })

  it('shows the wake-up notice only while a request is slow', async () => {
    server.use(
      http.get('*/api/v1/ping', async () => {
        await delay(120)
        return HttpResponse.json({ ok: true })
      }),
    )
    render(<ServerWakeNotice />)
    expect(screen.queryByRole('status')).not.toBeInTheDocument()

    let pending!: Promise<unknown>
    act(() => {
      pending = apiFetch('/ping', { auth: false })
    })
    expect(await screen.findByRole('status')).toHaveTextContent(
      'Waking up the server',
    )
    await act(async () => {
      await pending
    })
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
  })
})
