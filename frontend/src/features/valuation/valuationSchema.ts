import { z } from 'zod'
import { LIMITS } from '@/lib/carCatalog'

const number = (value: number) => value.toLocaleString('en-US')
const yearMessage = `Year must be between ${LIMITS.yearMin} and ${LIMITS.yearMax}`
const mileageMessage = `Mileage must be between 0 and ${number(LIMITS.mileageMax)} miles`
const engineMessage = `Engine capacity must be between ${LIMITS.engineMin.toFixed(1)} and ${LIMITS.engineMax.toFixed(1)} liters`
const ownersMessage = `Owner count must be between ${LIMITS.ownersMin} and ${LIMITS.ownersMax}`

export const carInputSchema = z.object({
  make: z
    .string()
    .min(1, 'Select a make')
    .max(60, 'Make must be 60 characters or fewer'),
  model: z
    .string()
    .min(1, 'Select a model')
    .max(60, 'Model must be 60 characters or fewer'),
  year: z
    .number({ error: 'Enter a valid year' })
    .int('Year must be a whole number')
    .min(LIMITS.yearMin, yearMessage)
    .max(LIMITS.yearMax, yearMessage),
  mileage: z
    .number({ error: 'Enter valid mileage' })
    .int('Mileage must be a whole number')
    .min(0, mileageMessage)
    .max(LIMITS.mileageMax, mileageMessage),
  fuel_type: z.enum(['Petrol', 'Diesel', 'Hybrid', 'Electric'], {
    error: 'Select a fuel type',
  }),
  transmission: z.enum(['Manual', 'Automatic'], {
    error: 'Select a transmission',
  }),
  body_type: z.enum(['Sedan', 'SUV', 'Hatchback', 'Coupe', 'Pickup'], {
    error: 'Select a body type',
  }),
  engine_capacity: z
    .number({ error: 'Enter a valid engine capacity' })
    .min(LIMITS.engineMin, engineMessage)
    .max(LIMITS.engineMax, engineMessage),
  owner_count: z
    .number({ error: 'Enter the owner count' })
    .int('Owner count must be a whole number')
    .min(LIMITS.ownersMin, ownersMessage)
    .max(LIMITS.ownersMax, ownersMessage),
})

export type ValuationFormValues = z.infer<typeof carInputSchema>
