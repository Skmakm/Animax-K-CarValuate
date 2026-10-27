import type {
  BodyType,
  CarInput,
  FuelType,
  Quote,
  Transmission,
  User,
  Valuation,
  ValuationResponse,
} from '@/lib/types'

export const testUser: User = {
  id: 1,
  name: 'Jane Doe',
  email: 'jane@example.com',
  created_at: '2026-01-15T10:00:00Z',
}

export const testPassword = 'password123'

export const carFixture: CarInput = {
  make: 'Toyota',
  model: 'Corolla',
  year: 2019,
  mileage: 65000,
  fuel_type: 'Petrol',
  transmission: 'Automatic',
  body_type: 'Sedan',
  engine_capacity: 1.8,
  owner_count: 1,
}

export const valuationFixture: Valuation = {
  price: 18450,
  price_low: 16995,
  price_high: 20100,
  currency: 'USD',
  model_version: 'v2.3.1',
  attributions: [
    { feature: 'make', impact: 26.5 },
    { feature: 'year', impact: 21.8 },
    { feature: 'mileage', impact: 17.2 },
    { feature: 'engine_capacity', impact: 8.9 },
    { feature: 'fuel_type', impact: 4.6 },
  ],
}

export const valuationResponseFixture: ValuationResponse = {
  car: carFixture,
  valuation: valuationFixture,
  quote_id: null,
}

const CARS: ReadonlyArray<readonly [string, string]> = [
  ['Toyota', 'Corolla'],
  ['Honda', 'Civic'],
  ['Ford', 'F-150'],
  ['Volkswagen', 'Golf'],
  ['Hyundai', 'Elantra'],
  ['Mazda', 'Mazda3'],
]

function round2(value: number): number {
  return Math.round(value * 100) / 100
}

export const quotesFixture: Quote[] = Array.from({ length: 15 }, (_, index) => {
  const [make, model] = CARS[index % CARS.length]
  const fuelTypes: FuelType[] = ['Petrol', 'Diesel', 'Hybrid', 'Electric']
  const transmissions: Transmission[] = ['Manual', 'Automatic']
  const bodyTypes: BodyType[] = ['Sedan', 'SUV', 'Hatchback', 'Coupe', 'Pickup']
  const price = 25000 - index * 730
  return {
    id: index + 1,
    make,
    model,
    year: 2015 + (index % 9),
    mileage: 20000 + index * 9000,
    fuel_type: fuelTypes[index % fuelTypes.length],
    transmission: transmissions[index % transmissions.length],
    body_type: bodyTypes[index % bodyTypes.length],
    engine_capacity: round2(1 + (index % 5) * 0.4),
    owner_count: (index % 5) + 1,
    predicted_price: round2(price),
    price_low: round2(price * 0.92),
    price_high: round2(price * 1.09),
    currency: 'USD',
    model_version: 'v2.3.1',
    created_at: new Date(
      Date.UTC(2026, 8, 1) - index * 3 * 86_400_000,
    ).toISOString(),
  }
})
