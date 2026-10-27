import type { BodyType, FuelType, Transmission } from './types'

export const CAR_CATALOG: Record<string, readonly string[]> = {
  Toyota: ['Corolla', 'Camry', 'RAV4'],
  Honda: ['Civic', 'Accord', 'CR-V'],
  Ford: ['Focus', 'Fusion', 'F-150'],
  Volkswagen: ['Golf', 'Passat', 'Tiguan'],
  Hyundai: ['Accent', 'Elantra', 'Tucson'],
  Kia: ['Rio', 'Forte', 'Sportage'],
  Mazda: ['Mazda3', 'CX-5', 'MX-5'],
  Nissan: ['Versa', 'Altima', 'Rogue'],
  Chevrolet: ['Malibu', 'Equinox', 'Silverado'],
  BMW: ['3 Series', '5 Series', 'X5'],
  'Mercedes-Benz': ['C-Class', 'E-Class', 'GLC'],
  Audi: ['A3', 'A4', 'Q5'],
}

export const CAR_MAKES: readonly string[] = Object.keys(CAR_CATALOG)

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
  return CAR_CATALOG[make] ?? []
}
