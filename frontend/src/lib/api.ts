/**
 * Typed API client for the CarValuate backend.
 *
 * Token strategy (deliberate trade-off):
 * - Access token lives in memory only (lost on reload, not readable from other
 *   scripts or XSS-persisted storage).
 * - Refresh token is persisted in localStorage as a chosen fallback so a reload
 *   can silently restore the session; it is rotated by the backend on every use.
 *
 * All errors surface as ApiError with problem-details fields normalized in.
 */
import { networkTiming, sleep, trackRequest } from './serverStatus'
import type { FieldError, ProblemDetails, TokenPair } from './types'

const API_PREFIX = '/api/v1'
// Trimmed so a stray space or newline pasted into the hosting dashboard cannot
// produce an invalid URL that fails every request.
const configuredBaseUrl = (import.meta.env.VITE_API_URL ?? '')
  .trim()
  .replace(/\/+$/, '')

export const REFRESH_STORAGE_KEY = 'carvaluate.refresh_token'

export class ApiError extends Error {
  readonly status: number
  readonly title: string
  readonly detail: string
  readonly errors: FieldError[]

  constructor(
    status: number,
    title: string,
    detail: string,
    errors: FieldError[] = [],
  ) {
    super(detail || title || `Request failed with status ${status}`)
    this.name = 'ApiError'
    this.status = status
    this.title = title
    this.detail = detail
    this.errors = errors
  }
}

export function resolveUrl(path: string): string {
  if (configuredBaseUrl !== '')
    return `${configuredBaseUrl}${API_PREFIX}${path}`
  return new URL(`${API_PREFIX}${path}`, window.location.origin).href
}

let accessToken: string | null = null

export function getAccessToken(): string | null {
  return accessToken
}

export function setAccessToken(token: string | null): void {
  accessToken = token
}

export function getRefreshToken(): string | null {
  try {
    return localStorage.getItem(REFRESH_STORAGE_KEY)
  } catch {
    return null
  }
}

export function setRefreshToken(token: string | null): void {
  try {
    if (token === null) localStorage.removeItem(REFRESH_STORAGE_KEY)
    else localStorage.setItem(REFRESH_STORAGE_KEY, token)
  } catch {
    /* storage unavailable (private mode); session stays in memory */
  }
}

type SessionEndListener = () => void
const sessionEndListeners = new Set<SessionEndListener>()

export function onSessionEnd(listener: SessionEndListener): () => void {
  sessionEndListeners.add(listener)
  return () => {
    sessionEndListeners.delete(listener)
  }
}

function emitSessionEnd(): void {
  for (const listener of sessionEndListeners) listener()
}

export function clearSession(): void {
  setAccessToken(null)
  setRefreshToken(null)
  emitSessionEnd()
}

/**
 * Ask the server to revoke the session's refresh tokens.
 *
 * Best effort by design: never rejects, so a signed-out client stays signed
 * out even when the server is unreachable. Deliberately does not go through
 * `request()`, which would try to refresh the session on a 401.
 */
export async function requestLogout(): Promise<void> {
  const token = getAccessToken()
  if (token === null) return
  try {
    await fetch(resolveUrl('/auth/logout'), {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        Authorization: `Bearer ${token}`,
      },
    })
  } catch {
    /* offline or server unavailable; the local session is cleared regardless */
  }
}

let refreshInFlight: Promise<boolean> | null = null

export async function refreshSession(): Promise<boolean> {
  if (!refreshInFlight) {
    refreshInFlight = performRefresh().finally(() => {
      refreshInFlight = null
    })
  }
  return refreshInFlight
}

async function performRefresh(): Promise<boolean> {
  const refreshToken = getRefreshToken()
  if (refreshToken === null) return false
  try {
    const response = await fetch(resolveUrl('/auth/refresh'), {
      method: 'POST',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ refresh_token: refreshToken }),
    })
    if (!response.ok) {
      clearSession()
      return false
    }
    const tokens = (await response.json()) as TokenPair
    setAccessToken(tokens.access_token)
    setRefreshToken(tokens.refresh_token)
    return true
  } catch {
    clearSession()
    return false
  }
}

export interface ApiFetchOptions {
  method?: string
  body?: unknown
  auth?: boolean
  headers?: Record<string, string>
  signal?: AbortSignal
}

export async function apiFetch<T>(
  path: string,
  options: ApiFetchOptions = {},
): Promise<T> {
  return request<T>(path, options, false)
}

const RETRYABLE_STATUSES = new Set([502, 503, 504])

/**
 * fetch with wake-up tracking and retries.
 *
 * Only GET requests are retried (on a network failure or a 502/503/504 while
 * the host restarts): they are safe to repeat. A POST that might already have
 * reached the server (e.g. saving a quote) is never sent twice.
 */
async function fetchWithRetry(
  url: string,
  init: RequestInit,
): Promise<Response> {
  const done = trackRequest()
  const retryable = (init.method ?? 'GET').toUpperCase() === 'GET'
  const delays = retryable ? networkTiming.retryDelaysMs : []
  try {
    for (let attempt = 0; ; attempt += 1) {
      try {
        const response = await fetch(url, init)
        if (
          !RETRYABLE_STATUSES.has(response.status) ||
          attempt >= delays.length
        )
          return response
      } catch (error) {
        if (init.signal?.aborted) throw error
        if (attempt >= delays.length)
          throw new ApiError(
            0,
            'Network error',
            'Could not reach the server. Check your connection and try again.',
          )
      }
      await sleep(delays[attempt])
    }
  } finally {
    done()
  }
}

async function request<T>(
  path: string,
  options: ApiFetchOptions,
  isRetry: boolean,
): Promise<T> {
  const { method = 'GET', body, auth = true, headers = {}, signal } = options

  const finalHeaders: Record<string, string> = {
    Accept: 'application/json',
    ...headers,
  }
  if (body !== undefined) finalHeaders['Content-Type'] = 'application/json'
  const token = getAccessToken()
  if (auth && token !== null) finalHeaders.Authorization = `Bearer ${token}`

  const response = await fetchWithRetry(resolveUrl(path), {
    method,
    headers: finalHeaders,
    body: body !== undefined ? JSON.stringify(body) : undefined,
    signal,
  })

  if (
    response.status === 401 &&
    auth &&
    !isRetry &&
    getRefreshToken() !== null
  ) {
    const refreshed = await refreshSession()
    if (refreshed) return request<T>(path, options, true)
  }

  if (!response.ok) throw await toApiError(response)
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

async function toApiError(response: Response): Promise<ApiError> {
  let title = `Request failed with status ${response.status}`
  let detail = 'Something went wrong. Please try again.'
  let errors: FieldError[] = []
  try {
    const problem = (await response.json()) as ProblemDetails
    if (typeof problem?.title === 'string') title = problem.title
    if (typeof problem?.detail === 'string') detail = problem.detail
    if (Array.isArray(problem?.errors)) errors = problem.errors
  } catch {
    /* non-JSON error body; keep defaults */
  }
  return new ApiError(response.status, title, detail, errors)
}

export function describeApiError(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.errors.length > 0) {
      const first = error.errors[0]
      const field = first.field.split('.').pop() ?? ''
      const label =
        field === ''
          ? ''
          : `${field.charAt(0).toUpperCase()}${field.slice(1)}: `
      return `${label}${first.message}`
    }
    return error.detail || error.title
  }
  if (error instanceof Error && error.message !== '') return error.message
  return 'Something went wrong. Please try again.'
}
