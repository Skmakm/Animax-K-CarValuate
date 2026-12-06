import { useNavigate } from 'react-router-dom'
import { useMutation } from '@tanstack/react-query'
import { useForm, useWatch } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import { apiFetch, describeApiError } from '@/lib/api'
import type { CarInput, ValuationResponse } from '@/lib/types'
import {
  BODY_TYPES,
  CAR_MAKES,
  FUEL_TYPES,
  LIMITS,
  TRANSMISSIONS,
  modelSpec,
  modelsForMake,
} from '@/lib/carCatalog'
import { Button } from '@/components/ui/Button'
import { Field } from '@/components/ui/Field'
import { inputStyles } from '@/components/ui/styles'
import { useAuth } from '@/features/auth/AuthContext'
import { carInputSchema, type ValuationFormValues } from './valuationSchema'

export function ValuationForm() {
  const { user } = useAuth()
  const navigate = useNavigate()

  const {
    register,
    handleSubmit,
    control,
    setValue,
    formState: { errors },
  } = useForm<ValuationFormValues>({
    resolver: zodResolver(carInputSchema),
  })

  const mutation = useMutation({
    mutationFn: (car: CarInput) =>
      apiFetch<ValuationResponse>('/valuations', {
        method: 'POST',
        body: { car, save: user !== null },
      }),
    onSuccess: (data) => {
      navigate('/valuation/result', { state: { valuation: data } })
    },
  })

  const selectedMake = useWatch({ control, name: 'make' }) ?? ''
  const selectedModel = useWatch({ control, name: 'model' }) ?? ''
  const models = modelsForMake(selectedMake)
  const spec = modelSpec(selectedMake, selectedModel)

  // Picking a model pre-fills what it is normally sold as, so the form starts
  // from a realistic car (a RAV4 is an SUV with a ~2.7 L engine). Both stay
  // editable for unusual cars.
  function applyModelDefaults(model: string) {
    const defaults = modelSpec(selectedMake, model)
    if (defaults === undefined) return
    setValue('body_type', defaults.body_type, { shouldValidate: true })
    setValue('engine_capacity', defaults.engine_capacity, {
      shouldValidate: true,
    })
  }

  function onSubmit(values: ValuationFormValues) {
    mutation.mutate(values)
  }

  return (
    <form
      onSubmit={handleSubmit(onSubmit)}
      noValidate
      aria-label="Car valuation form"
      className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3"
    >
      <Field id="make" label="Make" error={errors.make?.message}>
        <select
          id="make"
          className={inputStyles}
          aria-invalid={errors.make ? true : undefined}
          aria-describedby={errors.make ? 'make-error' : undefined}
          {...register('make', {
            onChange: () => setValue('model', '', { shouldValidate: false }),
          })}
        >
          <option value="">Select make</option>
          {CAR_MAKES.map((make) => (
            <option key={make} value={make}>
              {make}
            </option>
          ))}
        </select>
      </Field>

      <Field id="model" label="Model" error={errors.model?.message}>
        <select
          id="model"
          className={inputStyles}
          disabled={selectedMake === ''}
          aria-invalid={errors.model ? true : undefined}
          aria-describedby={errors.model ? 'model-error' : undefined}
          {...register('model', {
            onChange: (event: { target: { value: string } }) =>
              applyModelDefaults(event.target.value),
          })}
        >
          <option value="">
            {selectedMake === '' ? 'Select a make first' : 'Select model'}
          </option>
          {models.map((model) => (
            <option key={model} value={model}>
              {model}
            </option>
          ))}
        </select>
      </Field>

      <Field
        id="year"
        label="Year"
        error={errors.year?.message}
        hint={`${LIMITS.yearMin} – ${LIMITS.yearMax}`}
      >
        <input
          id="year"
          type="number"
          inputMode="numeric"
          min={LIMITS.yearMin}
          max={LIMITS.yearMax}
          step={1}
          placeholder="e.g. 2019"
          className={inputStyles}
          aria-invalid={errors.year ? true : undefined}
          aria-describedby={errors.year ? 'year-error' : 'year-hint'}
          {...register('year', { valueAsNumber: true })}
        />
      </Field>

      <Field
        id="mileage"
        label="Mileage (miles)"
        error={errors.mileage?.message}
        hint="Current odometer reading"
      >
        <input
          id="mileage"
          type="number"
          inputMode="numeric"
          min={0}
          max={LIMITS.mileageMax}
          step={1}
          placeholder="e.g. 65000"
          className={inputStyles}
          aria-invalid={errors.mileage ? true : undefined}
          aria-describedby={errors.mileage ? 'mileage-error' : 'mileage-hint'}
          {...register('mileage', { valueAsNumber: true })}
        />
      </Field>

      <Field
        id="engine_capacity"
        label="Engine (L)"
        error={errors.engine_capacity?.message}
        hint={
          spec === undefined
            ? `${LIMITS.engineMin.toFixed(1)} – ${LIMITS.engineMax.toFixed(1)} liters`
            : `Typical for this model: ${spec.engine_capacity.toFixed(1)} L`
        }
      >
        <input
          id="engine_capacity"
          type="number"
          inputMode="decimal"
          min={LIMITS.engineMin}
          max={LIMITS.engineMax}
          step={0.1}
          placeholder="e.g. 1.8"
          className={inputStyles}
          aria-invalid={errors.engine_capacity ? true : undefined}
          aria-describedby={
            errors.engine_capacity
              ? 'engine_capacity-error'
              : 'engine_capacity-hint'
          }
          {...register('engine_capacity', { valueAsNumber: true })}
        />
      </Field>

      <Field
        id="owner_count"
        label="Owners"
        error={errors.owner_count?.message}
        hint={`${LIMITS.ownersMin} – ${LIMITS.ownersMax}`}
      >
        <input
          id="owner_count"
          type="number"
          inputMode="numeric"
          min={LIMITS.ownersMin}
          max={LIMITS.ownersMax}
          step={1}
          placeholder="e.g. 1"
          className={inputStyles}
          aria-invalid={errors.owner_count ? true : undefined}
          aria-describedby={
            errors.owner_count ? 'owner_count-error' : 'owner_count-hint'
          }
          {...register('owner_count', { valueAsNumber: true })}
        />
      </Field>

      <Field id="fuel_type" label="Fuel type" error={errors.fuel_type?.message}>
        <select
          id="fuel_type"
          className={inputStyles}
          aria-invalid={errors.fuel_type ? true : undefined}
          aria-describedby={errors.fuel_type ? 'fuel_type-error' : undefined}
          {...register('fuel_type')}
        >
          <option value="">Select fuel type</option>
          {FUEL_TYPES.map((fuel) => (
            <option key={fuel} value={fuel}>
              {fuel}
            </option>
          ))}
        </select>
      </Field>

      <Field
        id="transmission"
        label="Transmission"
        error={errors.transmission?.message}
      >
        <select
          id="transmission"
          className={inputStyles}
          aria-invalid={errors.transmission ? true : undefined}
          aria-describedby={
            errors.transmission ? 'transmission-error' : undefined
          }
          {...register('transmission')}
        >
          <option value="">Select transmission</option>
          {TRANSMISSIONS.map((transmission) => (
            <option key={transmission} value={transmission}>
              {transmission}
            </option>
          ))}
        </select>
      </Field>

      <Field id="body_type" label="Body type" error={errors.body_type?.message}>
        <select
          id="body_type"
          className={inputStyles}
          aria-invalid={errors.body_type ? true : undefined}
          aria-describedby={errors.body_type ? 'body_type-error' : undefined}
          {...register('body_type')}
        >
          <option value="">Select body type</option>
          {BODY_TYPES.map((body) => (
            <option key={body} value={body}>
              {body}
            </option>
          ))}
        </select>
      </Field>

      {mutation.isError ? (
        <p
          role="alert"
          className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/50 dark:text-red-300 sm:col-span-2 lg:col-span-3"
        >
          {describeApiError(mutation.error)}
        </p>
      ) : null}

      <div className="sm:col-span-2 lg:col-span-3">
        <Button
          type="submit"
          size="lg"
          isLoading={mutation.isPending}
          className="w-full sm:w-auto"
        >
          Get my estimate
        </Button>
        {user === null ? (
          <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
            No account needed. Sign in first to save this quote to your history.
          </p>
        ) : null}
      </div>
    </form>
  )
}
