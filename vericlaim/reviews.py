"""Store claim assessments and append each human decision once."""

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import JSON, Column, LargeBinary, MetaData, String, Table
from sqlalchemy import create_engine, insert, select, update
from sqlalchemy.engine import URL


schema = MetaData()
claims = Table(
    "claims", schema,
    Column("receipt", String(36), primary_key=True),
    Column("reference", String, nullable=False),
    Column("route", String, nullable=False),
    Column("submitted_at", String, nullable=False),
    Column("assessment", JSON, nullable=False),
    Column("review", JSON(none_as_null=True)),
    Column("photo", LargeBinary),
    Column("photo_type", String),
)


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class ClaimStore:
    """Use the same review flow with local SQLite or Docker PostgreSQL."""

    def __init__(self, database_url: str | URL) -> None:
        self.engine = create_engine(database_url, pool_pre_ping=True, hide_parameters=True)
        schema.create_all(self.engine)

    def submit(self, assessment: dict, photo: bytes | None, photo_type: str | None) -> dict:
        decision = assessment["decision"]
        record = {
            "receipt": str(uuid4()),
            "reference": decision["claim_id"],
            "route": decision["route"],
            "submitted_at": utc_timestamp(),
            "assessment": assessment,
            "review": None,
            "photo": photo,
            "photo_type": photo_type,
        }
        with self.engine.begin() as connection:
            connection.execute(insert(claims).values(**record))
        return record

    def get(self, receipt: str) -> dict | None:
        query = select(
            claims.c.receipt, claims.c.reference, claims.c.route, claims.c.submitted_at,
            claims.c.assessment, claims.c.review, claims.c.photo_type,
        ).where(claims.c.receipt == receipt)
        with self.engine.connect() as connection:
            record = connection.execute(query).mappings().first()
        return dict(record) if record else None

    def photo(self, receipt: str) -> dict | None:
        query = select(claims.c.photo, claims.c.photo_type).where(claims.c.receipt == receipt)
        with self.engine.connect() as connection:
            record = connection.execute(query).mappings().first()
        return dict(record) if record and record["photo"] else None

    def list(self, view: str) -> list[dict]:
        query = select(claims.c.receipt, claims.c.reference, claims.c.route, claims.c.submitted_at)
        filters = {
            "pending": (claims.c.route != "automatic") & claims.c.review.is_(None),
            "reviewed": claims.c.review.is_not(None),
            "automatic": claims.c.route == "automatic",
        }
        with self.engine.connect() as connection:
            result = connection.execute(
                query.where(filters[view]).order_by(claims.c.submitted_at.desc(), claims.c.receipt)
            ).mappings()
            return [dict(record) for record in result]

    def resolve(self, receipt: str, review: dict) -> bool:
        # A second or concurrent reviewer cannot overwrite a completed decision.
        query = update(claims).where(
            claims.c.receipt == receipt, claims.c.route != "automatic", claims.c.review.is_(None)
        ).values(review=review)
        with self.engine.begin() as connection:
            return connection.execute(query).rowcount == 1


def claimant_status(record: dict) -> dict:
    """Return the receipt and outcome fields intended for the claimant."""
    status = {
        "receipt": record["receipt"],
        "reference": record["reference"],
        "submitted_at": record["submitted_at"],
        "status": "in_review",
    }
    if record["review"]:
        review = record["review"]
        status.update(status="decided", outcome=review["outcome"], explanation=review["reason"])
    elif record["route"] == "automatic":
        decision = record["assessment"]["decision"]
        status.update(
            status="decided", outcome=decision["decision"], explanation=decision["explanation"],
            eligible_amount_eur=decision["eligible_amount_eur"],
        )
    return status
