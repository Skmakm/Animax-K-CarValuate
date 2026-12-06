import type { BodyType, FuelType, Transmission } from './types'
import catalog from './carCatalog.json'

// Single source for the form's catalog and limits. The JSON is generated from
// ml/schema.py + ml/data/cars.csv, and backend/tests/test_contract_drift.py
// fails CI if it drifts from what the model was trained on.

export interface ModelSpec {
  /** The body type this model is sold as (the training data's catalog value). */
  body_type: BodyType
  /** Median engine size for this model in the training data, in liters. */
  engine_capacity: number
}

const MODELS = catalog.models as Record<string, Record<string, ModelSpec>>

export const LIMITS = {
  yearMin: catalog.limits.year[0],
  yearMax: catalog.limits.year[1],
  mileageMax: catalog.limits.mileage_max,
  engineMin: catalog.limits.engine_capacity[0],
  engineMax: catalog.limits.engine_capacity[1],
  ownersMin: catalog.limits.owner_count[0],
  ownersMax: catalog.limits.owner_count[1],
} as const

export const CAR_MAKES: readonly string[] = Object.keys(MODELS)

export const FUEL_TYPES: readonly FuelType[] = [
  'Petrol',
  'Diesel',
  'Hybrid',
  'Electric',
]
export const TRANSMISSIONS: readonly Transmission[] = ['Manual', 'Automatic']
export const BODY_TYPES: readonly BodyType[] = [
  'Sedan',
  'SUV',
  'Hatchback',
  'Coupe',
  'Pickup',
]

export function modelsForMake(make: string): readonly string[] {
  return Object.keys(MODELS[make] ?? {})
}

export function modelSpec(make: string, model: string): ModelSpec | undefined {
  return MODELS[make]?.[model]
}
