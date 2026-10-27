import { useState } from 'react'
import { Link, Navigate, useNavigate } from 'react-router-dom'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { z } from 'zod'
import { ApiError, describeApiError } from '@/lib/api'
import { Button } from '@/components/ui/Button'
import { Field } from '@/components/ui/Field'
import { cardStyles, inputStyles } from '@/components/ui/styles'
import { useAuth } from './AuthContext'

const registerSchema = z.object({
  name: z.string().min(1, 'Name is required').max(120, 'Name is too long'),
  email: z
    .string()
    .min(1, 'Email is required')
    .email('Enter a valid email address'),
  password: z.string().min(8, 'Password must be at least 8 characters'),
})

type RegisterValues = z.infer<typeof registerSchema>

export function RegisterPage() {
  const { user, isLoading, register: registerAccount } = useAuth()
  const navigate = useNavigate()
  const [formError, setFormError] = useState<string | null>(null)

  const {
    register,
    handleSubmit,
    formState: { errors, isSubmitting },
  } = useForm<RegisterValues>({ resolver: zodResolver(registerSchema) })

  if (user !== null && !isLoading) return <Navigate to="/dashboard" replace />

  async function onSubmit(values: RegisterValues) {
    setFormError(null)
    try {
      await registerAccount(values.name, values.email, values.password)
      navigate('/dashboard', { replace: true })
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) {
        setFormError(
          'An account with this email already exists. Try signing in instead.',
        )
      } else {
        setFormError(describeApiError(error))
      }
    }
  }

  return (
    <section
      aria-labelledby="register-heading"
      className="mx-auto max-w-md py-8"
    >
      <div className={cardStyles}>
        <h1 id="register-heading" className="text-2xl font-bold tracking-tight">
          Create your account
        </h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
          Save valuations and revisit them any time.
        </p>
        <form
          onSubmit={handleSubmit(onSubmit)}
          noValidate
          className="mt-6 space-y-4"
        >
          <Field id="name" label="Name" error={errors.name?.message}>
            <input
              id="name"
              type="text"
              autoComplete="name"
              placeholder="Jane Doe"
              className={inputStyles}
              aria-invalid={errors.name ? true : undefined}
              aria-describedby={errors.name ? 'name-error' : undefined}
              {...register('name')}
            />
          </Field>
          <Field id="email" label="Email" error={errors.email?.message}>
            <input
              id="email"
              type="email"
              autoComplete="email"
              placeholder="you@example.com"
              className={inputStyles}
              aria-invalid={errors.email ? true : undefined}
              aria-describedby={errors.email ? 'email-error' : undefined}
              {...register('email')}
            />
          </Field>
          <Field
            id="password"
            label="Password"
            error={errors.password?.message}
            hint="At least 8 characters"
          >
            <input
              id="password"
              type="password"
              autoComplete="new-password"
              placeholder="Create a password"
              className={inputStyles}
              aria-invalid={errors.password ? true : undefined}
              aria-describedby={
                errors.password ? 'password-error' : 'password-hint'
              }
              {...register('password')}
            />
          </Field>
          {formError ? (
            <p
              role="alert"
              className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/50 dark:text-red-300"
            >
              {formError}
            </p>
          ) : null}
          <Button type="submit" isLoading={isSubmitting} className="w-full">
            Create account
          </Button>
        </form>
        <p className="mt-4 text-center text-sm text-slate-600 dark:text-slate-300">
          Already have an account?{' '}
          <Link
            to="/login"
            className="font-medium text-brand-700 hover:underline dark:text-brand-300"
          >
            Sign in
          </Link>
        </p>
      </div>
    </section>
  )
}
