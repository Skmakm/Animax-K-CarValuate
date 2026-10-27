import { beforeEach, describe, expect, it, vi } from 'vitest'
import {
  ApiError,
  apiFetch,
  clearSession,
  getAccessToken,
  getRefreshToken,
  onSessionEnd,
  setAccessToken,
  setRefreshToken,
} from '@/lib/api'
import type { HistoryResponse, User } from '@/lib/types'
import { server } from './server'

beforeEach(() => {
  clearSession()
  localStorage.clear()
})

describe('api client', () => {
  it('attaches the in-memory access token as a Bearer header', async () => {
    setAccessToken('access-token-1')

    const me = await apiFetch<User>('/auth/me')

    expect(me.email).toBe('jane@example.com')
    expect(getAccessToken()).toBe('access-token-1')
  })

  it('silently refreshes on 401, rotates tokens, and retries the original request once', async () => {
    setAccessToken('expired-access')
    setRefreshToken('stale-refresh-token')

    const refreshCalls: string[] = []
    const listener = ({ request }: { request: Request }) => {
      if (request.url.includes('/auth/refresh')) refreshCalls.push(request.url)
    }
    server.events.on('request:start', listener)

    const history = await apiFetch<HistoryResponse>(
      '/valuations/history?limit=10&offset=0',
    )
    server.events.removeListener('request:start', listener)

    expect(history.total).toBe(15)
    expect(history.items).toHaveLength(10)
    expect(refreshCalls).toHaveLength(1)
    expect(getAccessToken()).toBe('rotated-access')
    expect(getRefreshToken()).toBe('rotated-refresh')
  })

  it('uses a single-flight refresh for concurrent 401s', async () => {
    setAccessToken('expired-access')
    setRefreshToken('stale-refresh-token')

    const refreshCalls: string[] = []
    const listener = ({ request }: { request: Request }) => {
      if (request.url.includes('/auth/refresh')) refreshCalls.push(request.url)
    }
    server.events.on('request:start', listener)

    const [first, second] = await Promise.all([
      apiFetch<HistoryResponse>('/valuations/history?limit=5&offset=0'),
      apiFetch<HistoryResponse>('/valuations/history?limit=5&offset=5'),
    ])
    server.events.removeListener('request:start', listener)

    expect(first.items).toHaveLength(5)
    expect(second.items).toHaveLength(5)
    expect(refreshCalls).toHaveLength(1)
  })

  it('clears the session and notifies listeners when the refresh fails', async () => {
    setAccessToken('expired-access')
    setRefreshToken('expired-refresh-token')
    const sessionEnded = vi.fn()
    const unsubscribe = onSessionEnd(sessionEnded)

    await expect(apiFetch<User>('/auth/me')).rejects.toBeInstanceOf(ApiError)
    await expect(apiFetch<User>('/auth/me')).rejects.toMatchObject({
      status: 401,
    })

    expect(getAccessToken()).toBeNull()
    expect(getRefreshToken()).toBeNull()
    expect(sessionEnded).toHaveBeenCalled()
    unsubscribe()
  })
})
