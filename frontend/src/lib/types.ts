export type FuelType = 'Petrol' | 'Diesel' | 'Hybrid' | 'Electric'
export type Transmission = 'Manual' | 'Automatic'
export type BodyType = 'Sedan' | 'SUV' | 'Hatchback' | 'Coupe' | 'Pickup'

export interface User {
  id: number
  name: string
  email: string
  created_at: string
}

export interface TokenPair {
  access_token: string
  refresh_token: string
  token_type: 'bearer'
  expires_in: number
}

export interface CarInput {
  make: string
  model: string
  year: number
  mileage: number
  fuel_type: FuelType
  transmission: Transmission
  body_type: BodyType
  engine_capacity: number
  owner_count: number
}

export interface Attribution {
  feature: string
  impact: number
}

export interface Valuation {
  price: number
  price_low: number
  price_high: number
  currency: string
  model_version: string
  attributions: Attribution[]
}

export interface ValuationResponse {
  car: CarInput
  valuation: Valuation
  quote_id: number | null
}

export interface BatchValuationResponse {
  results: Valuation[]
}

export interface Quote {
  id: number
  make: string
  model: string
  year: number
  mileage: number
  fuel_type: FuelType
  transmission: Transmission
  body_type: BodyType
  engine_capacity: number
  owner_count: number
  predicted_price: number
  price_low: number
  price_high: number
  currency: string
  model_version: string
  created_at: string
}

export interface HistoryResponse {
  items: Quote[]
  total: number
  limit: number
  offset: number
}

export interface FieldError {
  field: string
  message: string
  type: string
}

export interface ProblemDetails {
  type: string
  title: string
  status: number
  detail: string
  errors?: FieldError[]
}
