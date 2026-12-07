"""PostgreSQL persistence for accounts and investor assessments."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Dict

from dotenv import load_dotenv
# pyrefly: ignore[missing-import]
from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    text,
)
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Engine

load_dotenv()

metadata = MetaData()
users = Table(
    "users",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("name", String(120), nullable=False),
    Column("email", String(254), nullable=False),
    Column("issuer", String(512), nullable=False),
    Column("subject", String(255), nullable=False),
    UniqueConstraint("issuer", "subject", name="uq_users_oidc_identity"),
)
investor_profiles = Table(
    "investor_profiles",
    metadata,
    Column("user_id", Integer, ForeignKey("users.id"), primary_key=True),
    Column("profile_json", Text, nullable=False),
    Column("assessment_json", Text),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)


def database_url() -> str:
    """Return the configured database URL, without providing an unsafe fallback."""
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Configure it with your PostgreSQL connection URL."
        )
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


@lru_cache(maxsize=4)
def _engine_for(url: str) -> Engine:
    options: Dict[str, Any] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        options["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **options)


def initialize_database() -> None:
    _initialize_database(database_url())


def initialization_help(error: BaseException) -> str:
    """Map database startup failures to actionable, credential-safe guidance."""
    detail = str(getattr(error, "orig", error)).lower()
    if "password authentication failed" in detail:
        return (
            "PostgreSQL rejected the password for the configured database user. "
            "Update DATABASE_URL in your local .env with that user's actual password, "
            "then restart Streamlit. Do not share the password."
        )
    if "database" in detail and "does not exist" in detail:
        return (
            "The configured PostgreSQL database does not exist. Create it in PostgreSQL "
            "or update DATABASE_URL to an existing database, then restart Streamlit."
        )
    if "role" in detail and "does not exist" in detail:
        return (
            "The configured PostgreSQL user does not exist. Use an existing database "
            "user in DATABASE_URL or create that role, then restart Streamlit."
        )
    if any(message in detail for message in (
        "failed to resolve host",
        "could not translate host name",
        "name or service not known",
        "getaddrinfo failed",
    )):
        return (
            "The database host in DATABASE_URL could not be resolved. If your password "
            "contains URL-special characters such as @, :, /, #, or %, URL-encode the "
            "password portion before saving the connection URL."
        )
    if any(message in detail for message in (
        "connection refused",
        "could not connect",
        "connection timed out",
        "no route to host",
    )):
        return (
            "PostgreSQL could not be reached. Check that the PostgreSQL service is running "
            "and that DATABASE_URL has the correct host and port."
        )
    return (
        "Check DATABASE_URL in your local .env and confirm the PostgreSQL server and "
        "database are available. See the README for setup details."
    )


@lru_cache(maxsize=4)
def _initialize_database(url: str) -> None:
    engine = _engine_for(url)
    metadata.create_all(engine)
    if engine.dialect.name == "postgresql":
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE investor_profiles ENABLE ROW LEVEL SECURITY"
            ))
            connection.execute(text(
                "ALTER TABLE investor_profiles FORCE ROW LEVEL SECURITY"
            ))
            connection.execute(text(
                "DROP POLICY IF EXISTS investor_profile_owner ON investor_profiles"
            ))
            connection.execute(text("""
                CREATE POLICY investor_profile_owner ON investor_profiles
                USING (
                    user_id = NULLIF(current_setting('app.user_id', true), '')::INTEGER
                )
                WITH CHECK (
                    user_id = NULLIF(current_setting('app.user_id', true), '')::INTEGER
                )
            """))


def get_or_create_user(issuer: str, subject: str, name: str, email: str) -> int:
    if not issuer or not subject or not name or not email:
        raise ValueError("The identity provider must supply issuer, subject, name, and email.")
    if len(issuer) > 512 or len(subject) > 255 or len(name) > 120 or len(email) > 254:
        raise ValueError("The identity provider returned account details that are too long.")

    engine = _engine_for(database_url())
    if engine.dialect.name == "postgresql":
        insert = postgresql_insert
    elif engine.dialect.name == "sqlite":
        insert = sqlite_insert
    else:
        raise RuntimeError(f"Unsupported database dialect: {engine.dialect.name}")

    statement = insert(users).values(
        issuer=issuer, subject=subject, name=name, email=email
    )
    statement = statement.on_conflict_do_update(
        index_elements=[users.c.issuer, users.c.subject],
        set_={"name": name, "email": email},
    ).returning(users.c.id)
    with engine.begin() as connection:
        return int(connection.execute(statement).scalar_one())


def _set_user_context(connection: Any, user_id: int, dialect: str) -> None:
    if dialect == "postgresql":
        connection.execute(
            text("SELECT set_config('app.user_id', :user_id, true)"),
            {"user_id": str(user_id)},
        )


def load_profile(user_id: int) -> Dict[str, Any] | None:
    engine = _engine_for(database_url())
    with engine.begin() as connection:
        _set_user_context(connection, user_id, engine.dialect.name)
        row = connection.execute(
            investor_profiles.select().where(investor_profiles.c.user_id == user_id)
        ).mappings().first()
        return json.loads(row["profile_json"]) if row else None


def load_assessment(user_id: int) -> Dict[str, Any] | None:
    engine = _engine_for(database_url())
    with engine.begin() as connection:
        _set_user_context(connection, user_id, engine.dialect.name)
        row = connection.execute(
            investor_profiles.select().where(investor_profiles.c.user_id == user_id)
        ).mappings().first()
        return json.loads(row["assessment_json"]) if row and row["assessment_json"] else None


def save_profile(user_id: int, profile: Dict[str, Any]) -> None:
    engine = _engine_for(database_url())
    with engine.begin() as connection:
        _set_user_context(connection, user_id, engine.dialect.name)
        existing = connection.execute(
            investor_profiles.select().where(investor_profiles.c.user_id == user_id)
        ).mappings().first()
        values = {
            "user_id": user_id,
            "profile_json": json.dumps(profile),
            "assessment_json": None,
            "updated_at": datetime.now(timezone.utc),
        }
        if existing:
            connection.execute(
                investor_profiles.update()
                .where(investor_profiles.c.user_id == user_id)
                .values(**values)
            )
        else:
            connection.execute(investor_profiles.insert().values(**values))


def save_assessment(user_id: int, assessment: Dict[str, Any]) -> None:
    engine = _engine_for(database_url())
    with engine.begin() as connection:
        _set_user_context(connection, user_id, engine.dialect.name)
        result = connection.execute(
            investor_profiles.update()
            .where(investor_profiles.c.user_id == user_id)
            .values(
                assessment_json=json.dumps(assessment),
                updated_at=datetime.now(timezone.utc),
            )
        )
        if result.rowcount != 1:
            raise RuntimeError("Cannot save an assessment without a saved profile.")
