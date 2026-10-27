import type { ReactNode } from 'react'
import { errorTextStyles, hintStyles, labelStyles } from './styles'

interface FieldProps {
  id: string
  label: string
  error?: string
  hint?: string
  children: ReactNode
}

export function Field({ id, label, error, hint, children }: FieldProps) {
  return (
    <div>
      <label htmlFor={id} className={labelStyles}>
        {label}
      </label>
      {children}
      {error ? (
        <p id={`${id}-error`} role="alert" className={errorTextStyles}>
          {error}
        </p>
      ) : hint ? (
        <p id={`${id}-hint`} className={hintStyles}>
          {hint}
        </p>
      ) : null}
    </div>
  )
}
