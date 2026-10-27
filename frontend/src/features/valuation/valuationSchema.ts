import { z } from 'zod'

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
    .min(1950, 'Year must be between 1950 and 2027')
    .max(2027, 'Year must be between 1950 and 2027'),
  mileage: z
    .number({ error: 'Enter valid mileage' })
    .int('Mileage must be a whole number')
    .min(0, 'Mileage must be between 0 and 1,500,000 km')
    .max(1_500_000, 'Mileage must be between 0 and 1,500,000 km'),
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
    .min(0.5, 'Engine capacity must be between 0.5 and 9.0 liters')
    .max(9, 'Engine capacity must be between 0.5 and 9.0 liters'),
  owner_count: z
    .number({ error: 'Enter the owner count' })
    .int('Owner count must be a whole number')
    .min(1, 'Owner count must be between 1 and 5')
    .max(5, 'Owner count must be between 1 and 5'),
})

export type ValuationFormValues = z.infer<typeof carInputSchema>
