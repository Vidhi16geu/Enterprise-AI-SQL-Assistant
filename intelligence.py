from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.db.session import get_db
from app.schemas.intelligence import DiscoveryResponse, PlanGenerationRequest, PlanGenerationResponse, VirtualSchemaResponse
from app.services.database_discovery_service import discover_database_objects
from app.services.intelligence_planner_service import generate_ranked_plans
from app.services.virtual_schema_service import build_virtual_schema

router = APIRouter()


@router.get("/discovery", response_model=DiscoveryResponse)
def discover_objects(db: Session = Depends(get_db), current_user=Depends(get_current_user)):
    objects = discover_database_objects(db)
    return {
        "objects": [
            {
                "object_type": obj.object_type,
                "name": obj.name,
                "schema": obj.schema,
                "columns": obj.columns,
                "primary_key": obj.primary_key,
                "indexes": obj.indexes,
                "relationships": obj.relationships,
            }
            for obj in objects
        ]
    }


@router.get("/virtual-schema", response_model=VirtualSchemaResponse)
def get_virtual_schema(db: Session = Depends(get_db), current_user=Depends(get_current_user)):
    objects = discover_database_objects(db)
    virtual_objects, mapping = build_virtual_schema(objects)
    return {"objects": virtual_objects, "mapping": mapping.real_to_virtual}


@router.post("/plans", response_model=PlanGenerationResponse)
def generate_plans(payload: PlanGenerationRequest, db: Session = Depends(get_db), current_user=Depends(get_current_user)):
    return generate_ranked_plans(db, payload.prompt)
