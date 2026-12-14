"""Request and response bodies."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import settings

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# --------------------------------------------------------------------------- auth
class UserRegister(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    email: str = Field(max_length=255)
    password: str = Field(max_length=72)  # bcrypt ignores anything past 72 bytes

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Name is required")
        return v

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip().lower()
        if not _EMAIL.match(v):
            raise ValueError("Not a valid email address")
        return v

    @field_validator("password")
    @classmethod
    def _password(cls, v: str) -> str:
        if len(v) < settings.min_password_length:
            raise ValueError(f"Password must have at least {settings.min_password_length} characters")
        return v


class UserLogin(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class UserResponse(BaseModel):
    id: int
    name: str
    email: str
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


# --------------------------------------------------------------------------- files
class FileResponse(BaseModel):
    id: int
    filename: str
    filetype: Optional[str] = None
    public: bool = False
    parsed: bool = False
    status: Optional[str] = None
    owner_id: Optional[int] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class FileUpdate(BaseModel):
    public: Optional[bool] = None


# --------------------------------------------------------------------------- projects
class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    file1_id: int
    file2_id: int
    public: bool = False

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Project name is required")
        return v


class ProjectUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    public: Optional[bool] = None


class ProjectResponse(BaseModel):
    id: int
    name: str
    user_id: int
    file1_id: int
    file2_id: int
    public: bool = False
    is_owner: bool = True
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


# --------------------------------------------------------------------------- links
class LinkTypeResponse(BaseModel):
    id: int
    group: Optional[str] = None
    inner: Optional[str] = None
    value: Optional[str] = None
    public: bool = True
    # normalised views of inner/value (which column holds what differs between databases)
    name: Optional[str] = None
    uri: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class LinkCreate(BaseModel):
    project_id: int
    source_node: str = Field(min_length=1, max_length=1024)
    target_node: str = Field(min_length=1, max_length=1024)
    link_type_id: int
    suggestion_score: Optional[float] = Field(None, ge=0, le=100)


class LinkResponse(BaseModel):
    id: int
    project_id: int
    user_id: Optional[int] = None
    source_node: str
    target_node: str
    source_label: Optional[str] = None
    target_label: Optional[str] = None
    link_type_id: int
    suggestion_score: Optional[float] = None
    upvote: int = 0
    downvote: int = 0
    my_vote: int = 0
    created_at: Optional[datetime] = None
    link_type: Optional[LinkTypeResponse] = None

    model_config = ConfigDict(from_attributes=True)


class VoteCreate(BaseModel):
    link_id: int
    vote: int  # 1 = agree, -1 = disagree


class VoteResponse(BaseModel):
    id: int
    user_id: int
    project_id: int
    link_id: int
    vote: int
    created_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class VoteRequest(BaseModel):
    type: str  # upvote | downvote | remove


# --------------------------------------------------------------------------- alignment
class EvaluateRequest(BaseModel):
    pairs: Optional[List[List[str]]] = None
    use_existing_mappings: bool = False
    use_project_links: bool = False
    method: str = "hybrid"
    min_threshold: float = Field(0.6, ge=0, le=1)
    use_context: bool = False
    structural_threshold: float = Field(0.6, ge=0, le=1)
    propagation_iterations: int = Field(2, ge=0, le=5)
    weights: Optional[Dict[str, float]] = None


class AcceptRequest(BaseModel):
    method: str = "hybrid"
    min_threshold: float = Field(0.8, ge=0, le=1)
    relations: Optional[List[str]] = None
    use_context: bool = False
    structural_threshold: float = Field(0.6, ge=0, le=1)
    propagation_iterations: int = Field(2, ge=0, le=5)
    weights: Optional[Dict[str, float]] = None
