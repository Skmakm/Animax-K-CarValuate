"""Seed demo data: demo user + sample quotes.

Run: uv run python -m app.seed
"""

from __future__ import annotations

from app.core.config import get_settings
from app.core.security import hash_password
from app.db.models import Quote, User
from app.db.session import Base, SessionLocal, build_engine
from app.services import model_runtime

DEMO_EMAIL = "demo@carvaluate.io"
DEMO_PASSWORD = "DemoPass123!"

SAMPLE_CARS = [
    ("Toyota", "Corolla", 2019, 45000, "Petrol", "Automatic", "Sedan", 1.8, 2),
    ("BMW", "3 Series", 2021, 32000, "Petrol", "Automatic", "Sedan", 2.0, 1),
    ("Honda", "CR-V", 2018, 88000, "Hybrid", "Automatic", "SUV", 2.4, 3),
    ("Ford", "F-150", 2020, 65000, "Diesel", "Automatic", "Pickup", 3.5, 1),
    ("Volkswagen", "Golf", 2017, 120000, "Diesel", "Manual", "Hatchback", 2.0, 4),
]


def seed() -> None:
    """Create tables if needed, the demo user, and sample quotes."""
    settings = get_settings()
    engine = build_engine(settings.database_url)
    Base.metadata.create_all(engine)

    model_runtime.load_model(settings.ml_model_path)
    from app.services import valuation_service

    with SessionLocal() as db:
        existing = db.query(User).filter(User.email == DEMO_EMAIL).one_or_none()
        if existing is not None:
            print(f"Demo user already exists: {DEMO_EMAIL}")
            return

        user = User(
            email=DEMO_EMAIL,
            name="Demo User",
            hashed_password=hash_password(DEMO_PASSWORD),
        )
        db.add(user)
        db.commit()
        db.refresh(user)

        from app.schemas.valuation import CarInput

        for make, model, year, mileage, fuel, trans, body, engine_cap, owners in SAMPLE_CARS:
            car = CarInput(
                make=make,
                model=model,
                year=year,
                mileage=mileage,
                fuel_type=fuel,
                transmission=trans,
                body_type=body,
                engine_capacity=engine_cap,
                owner_count=owners,
            )
            result = valuation_service.predict_batch([car])[0]
            db.add(
                Quote(
                    user_id=user.id,
                    **car.model_dump(),
                    predicted_price=result.price,
                    price_low=result.price_low,
                    price_high=result.price_high,
                    currency=result.currency,
                    model_version=result.model_version,
                )
            )
        db.commit()
        print(f"Seeded demo user {DEMO_EMAIL} / {DEMO_PASSWORD} with {len(SAMPLE_CARS)} quotes.")


if __name__ == "__main__":
    seed()
