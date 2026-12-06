import { setupServer } from 'msw/node'
import { http, HttpResponse } from 'msw'
import type { CarInput, ProblemDetails } from '@/lib/types'
import {
  quotesFixture,
  testPassword,
  testUser,
  valuationFixture,
} from './fixtures'

const API = '*/api/v1'
const VALID_ACCESS = 'access-token-1'
const VALID_REFRESH = 'refresh-token-1'

function problem(status: number, title: string, detail: string) {
  const body: ProblemDetails = {
    type: 'about:blank',
    title,
    status,
    detail,
    errors: [
      {
        field: '_',
        message: detail,
        type: 'error',
      },
    ],
  }
  return HttpResponse.json(body, { status })
}

function isAuthed(request: Request): boolean {
  const header = request.headers.get('authorization')
  return (
    header === `Bearer ${VALID_ACCESS}` || header === 'Bearer rotated-access'
  )
}

export const server = setupServer(
  http.post(`${API}/auth/login`, async ({ request }) => {
    const body = (await request.json()) as { email: string; password: string }
    if (body.email === testUser.email && body.password === testPassword) {
      return HttpResponse.json({
        access_token: VALID_ACCESS,
        refresh_token: VALID_REFRESH,
        token_type: 'bearer',
        expires_in: 900,
      })
    }
    return problem(401, 'Unauthorized', 'Invalid email or password.')
  }),

  http.post(`${API}/auth/register`, async ({ request }) => {
    const body = (await request.json()) as {
      name: string
      email: string
      password: string
    }
    if (body.email === testUser.email) {
      return problem(
        409,
        'Conflict',
        'An account with this email already exists.',
      )
    }
    return HttpResponse.json(
      {
        id: 42,
        name: body.name,
        email: body.email,
        created_at: '2026-02-01T12:00:00Z',
      },
      { status: 201 },
    )
  }),

  http.post(`${API}/auth/refresh`, async ({ request }) => {
    const body = (await request.json()) as { refresh_token: string }
    if (body.refresh_token === 'stale-refresh-token') {
      return HttpResponse.json({
        access_token: 'rotated-access',
        refresh_token: 'rotated-refresh',
        token_type: 'bearer',
        expires_in: 900,
      })
    }
    if (
      body.refresh_token === VALID_REFRESH ||
      body.refresh_token === 'rotated-refresh'
    ) {
      return HttpResponse.json({
        access_token: VALID_ACCESS,
        refresh_token: VALID_REFRESH,
        token_type: 'bearer',
        expires_in: 900,
      })
    }
    return problem(401, 'Unauthorized', 'Refresh token is invalid or expired.')
  }),

  http.get(`${API}/auth/me`, ({ request }) => {
    if (isAuthed(request)) return HttpResponse.json(testUser)
    return problem(401, 'Unauthorized', 'Not authenticated.')
  }),

  http.post(`${API}/auth/logout`, ({ request }) => {
    if (isAuthed(request)) return new HttpResponse(null, { status: 204 })
    return problem(401, 'Unauthorized', 'Not authenticated.')
  }),

  http.post(`${API}/valuations`, async ({ request }) => {
    const body = (await request.json()) as { car: CarInput; save?: boolean }
    const shouldSave = body.save === true && isAuthed(request)
    return HttpResponse.json({
      car: body.car,
      valuation: valuationFixture,
      quote_id: shouldSave ? 42 : null,
    })
  }),

  http.get(`${API}/valuations/history`, ({ request }) => {
    if (!isAuthed(request))
      return problem(401, 'Unauthorized', 'Not authenticated.')
    const url = new URL(request.url)
    const limit = Number(url.searchParams.get('limit') ?? 10)
    const offset = Number(url.searchParams.get('offset') ?? 0)
    const items = quotesFixture.slice(offset, offset + limit)
    return HttpResponse.json({
      items,
      total: quotesFixture.length,
      limit,
      offset,
    })
  }),

  http.get(`${API}/valuations/:id`, ({ request, params }) => {
    if (!isAuthed(request))
      return problem(401, 'Unauthorized', 'Not authenticated.')
    const quote = quotesFixture.find(
      (entry) => String(entry.id) === String(params.id),
    )
    if (quote === undefined)
      return problem(404, 'Not Found', 'Quote not found.')
    return HttpResponse.json(quote)
  }),
)
