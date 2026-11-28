from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.db.fts import init_fts
from app.db.models import Base


def create_db_engine(url: str) -> Engine:
    engine = create_engine(url)

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_conn, _record) -> None:  # SQLite ignores FKs by default
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    return engine


def engine_from_settings(settings: Settings) -> Engine:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return create_db_engine(f"sqlite:///{settings.data_dir / 'codesense.db'}")


def init_db(engine: Engine) -> None:
    Base.metadata.create_all(engine)
    init_fts(engine)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)
