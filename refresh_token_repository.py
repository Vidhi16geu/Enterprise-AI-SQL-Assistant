from sqlalchemy.orm import Session

from app.models.refresh_token import RefreshToken


def create(db: Session, token: RefreshToken) -> RefreshToken:
    db.add(token)
    db.commit()
    db.refresh(token)
    return token


def get_by_hash(db: Session, token_hash: str) -> RefreshToken | None:
    return db.query(RefreshToken).filter(RefreshToken.token_hash == token_hash).first()


def revoke(db: Session, token: RefreshToken, replaced_by: str | None = None) -> RefreshToken:
    token.revoked = True
    token.replaced_by_token_hash = replaced_by
    from datetime import datetime, timezone

    token.revoked_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(token)
    return token
