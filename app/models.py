"""ORM models. The tables are created by the Laravel migrations of the AlignMe frontend;
these classes mirror them (create_all only matters for a fresh development database)."""
from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from app.database import Base


def utcnow() -> datetime:
    # naive UTC, like the values Laravel writes into the same columns
    return datetime.now(timezone.utc).replace(tzinfo=None)


class TimestampMixin:
    # Client-side defaults: the Laravel `timestamps()` columns have no database default.
    created_at = Column(DateTime, default=utcnow)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


class User(TimestampMixin, Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, nullable=False)
    email_verified_at = Column(DateTime, nullable=True)
    password = Column(String(255), nullable=False)
    remember_token = Column(String(100), nullable=True)


class File(TimestampMixin, Base):
    __tablename__ = "files"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    resource = Column(String(255))
    filetype = Column(String(50))
    public = Column(Boolean, default=False)
    parsed = Column(Boolean, default=False)
    status = Column(String(50), default="new")
    owner_id = Column(Integer, ForeignKey("users.id"))


class Project(TimestampMixin, Base):
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    file1_id = Column(Integer, ForeignKey("files.id"), nullable=False)
    file2_id = Column(Integer, ForeignKey("files.id"), nullable=False)
    # Shared projects can be opened and voted on by every signed-in user.
    public = Column(Boolean, default=False, nullable=False)

    user = relationship("User", backref="projects")
    file1 = relationship("File", foreign_keys=[file1_id])
    file2 = relationship("File", foreign_keys=[file2_id])


class LinkType(TimestampMixin, Base):
    __tablename__ = "link_types"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, default=0)
    group = Column(String(255))   # e.g. "SKOS"
    # The seeder stores the predicate URI in `inner` and the display name in `value`;
    # older rows have it the other way round. See link_type_uri / link_type_name.
    inner = Column(String(255))
    value = Column(String(255))
    public = Column(Boolean, default=True)

    links = relationship("Link", back_populates="link_type")


class Link(TimestampMixin, Base):
    __tablename__ = "links"

    id = Column(Integer, primary_key=True, index=True)
    project_id = Column(Integer, index=True, nullable=False)
    user_id = Column(Integer, index=True)
    source_node = Column(String(1024), nullable=False)
    target_node = Column(String(1024), nullable=False)
    link_type_id = Column(Integer, ForeignKey("link_types.id"), nullable=False)
    suggestion_score = Column(Float)   # 0-100, NULL for links made without a suggestion
    upvote = Column(Integer, default=0)
    downvote = Column(Integer, default=0)

    link_type = relationship("LinkType", back_populates="links")


class Vote(TimestampMixin, Base):
    __tablename__ = "votes"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)
    link_id = Column(Integer, ForeignKey("links.id"), nullable=False)
    vote = Column(Integer, nullable=False)  # 1 = agree, -1 = disagree
