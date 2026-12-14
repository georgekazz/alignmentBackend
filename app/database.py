from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import log, settings

_engine_kwargs = {"echo": settings.sql_echo, "future": True}
if settings.sqlalchemy_url.startswith("sqlite"):
    _engine_kwargs["connect_args"] = {"check_same_thread": False}
else:
    # MySQL drops idle connections after wait_timeout; check them before use.
    _engine_kwargs.update(pool_pre_ping=True, pool_recycle=3600)

engine = create_engine(settings.sqlalchemy_url, **_engine_kwargs)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def ensure_schema() -> None:
    """Create missing tables and add columns the models have but the database lacks.

    The Laravel migrations are the source of truth for the schema, but databases created by
    older versions of this API lack a few columns (projects.public, updated_at, ...). Columns
    are only ever added, as NULL-able or with a default; nothing is changed or dropped.
    """
    from app import models  # noqa: F401 - register the tables on Base.metadata

    Base.metadata.create_all(bind=engine)
    insp = inspect(engine)
    preparer = engine.dialect.identifier_preparer
    for table in Base.metadata.sorted_tables:
        if not insp.has_table(table.name):
            continue
        existing = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name in existing:
                continue
            ddl = f"{preparer.quote(col.name)} {col.type.compile(dialect=engine.dialect)}"
            default = getattr(col.default, "arg", None)
            if isinstance(default, bool):
                ddl += f" NOT NULL DEFAULT {int(default)}"
            else:
                ddl += " NULL"
            log.warning("Adding missing column %s.%s", table.name, col.name)
            with engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE {preparer.quote(table.name)} ADD COLUMN {ddl}"))
