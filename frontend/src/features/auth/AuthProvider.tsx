import { useCallback, useEffect, useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import {
  apiFetch,
  clearSession,
  getRefreshToken,
  onSessionEnd,
  refreshSession,
  requestLogout,
  setAccessToken,
  setRefreshToken,
} from '@/lib/api'
import type { TokenPair, User } from '@/lib/types'
import { AuthContext, type AuthContextValue } from './AuthContext'

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const queryClient = useQueryClient()

  useEffect(() => {
    let cancelled = false
    async function bootstrap() {
      if (getRefreshToken() === null) return
      const refreshed = await refreshSession()
      if (!refreshed || cancelled) return
      try {
        const me = await apiFetch<User>('/auth/me')
        if (!cancelled) setUser(me)
      } catch {
        /* session cleared by the api client; stay signed out */
      }
    }
    bootstrap().finally(() => {
      if (!cancelled) setIsLoading(false)
    })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => onSessionEnd(() => setUser(null)), [])

  const login = useCallback(async (email: string, password: string) => {
    const tokens = await apiFetch<TokenPair>('/auth/login', {
      method: 'POST',
      body: { email, password },
      auth: false,
    })
    setAccessToken(tokens.access_token)
    setRefreshToken(tokens.refresh_token)
    const me = await apiFetch<User>('/auth/me')
    setUser(me)
  }, [])

  const register = useCallback(
    async (name: string, email: string, password: string) => {
      await apiFetch('/auth/register', {
        method: 'POST',
        body: { name, email, password },
        auth: false,
      })
      await login(email, password)
    },
    [login],
  )

  const logout = useCallback(() => {
    // Revoke server-side first (best effort), then always clear locally.
    void requestLogout()
    clearSession()
    setUser(null)
    queryClient.clear()
  }, [queryClient])

  const value = useMemo<AuthContextValue>(
    () => ({ user, isLoading, login, register, logout }),
    [user, isLoading, login, register, logout],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
