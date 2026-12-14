from fastapi import APIRouter, Depends, Form, HTTPException
from sqlalchemy.orm import Session

from app.auth import create_access_token, find_user_by_email, get_current_user, hash_password, verify_password
from app.config import settings
from app.database import get_db
from app.models import User
from app.schemas import TokenResponse, UserLogin, UserRegister, UserResponse

router = APIRouter(tags=["auth"])


@router.post("/register", status_code=201)
def register(user: UserRegister, db: Session = Depends(get_db)):
    if find_user_by_email(db, user.email):
        raise HTTPException(status_code=400, detail="Email already registered")
    new_user = User(name=user.name, email=user.email, password=hash_password(user.password))
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return {"message": "User registered successfully", "user_id": new_user.id}


def _login(email: str, password: str, db: Session) -> TokenResponse:
    user = find_user_by_email(db, email)
    if not user or not verify_password(password, user.password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return TokenResponse(access_token=create_access_token(user.email), expires_in=settings.token_minutes * 60)


@router.post("/login", response_model=TokenResponse)
def login(user: UserLogin, db: Session = Depends(get_db)):
    return _login(user.email, user.password, db)


@router.post("/token", response_model=TokenResponse, include_in_schema=False)
def login_form(username: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    """OAuth2 password flow (used by the Authorize button of /docs)."""
    return _login(username, password, db)


@router.get("/me", response_model=UserResponse)
def read_me(current_user: User = Depends(get_current_user)):
    return current_user
