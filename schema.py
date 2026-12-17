from pydantic import BaseModel, ConfigDict


class ColumnInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    name: str
    type: str
    primary_key: bool = False
    nullable: bool | None = None
    default: str | None = None
    autoincrement: bool | str | None = None
    foreign_key: str | None = None


class PrimaryKeyInfo(BaseModel):
    columns: list[str]


class ForeignKeyInfo(BaseModel):
    constrained_columns: list[str]
    referred_schema: str | None = None
    referred_table: str
    referred_columns: list[str]
    name: str | None = None


class IndexInfo(BaseModel):
    name: str
    columns: list[str]
    unique: bool = False


class RelationshipInfo(BaseModel):
    source_table: str
    source_columns: list[str]
    target_table: str
    target_columns: list[str]
    constraint_name: str | None = None


class TableInfo(BaseModel):
    table: str
    schema: str | None = None
    columns: list[ColumnInfo]
    primary_key: PrimaryKeyInfo
    foreign_keys: list[ForeignKeyInfo]
    indexes: list[IndexInfo]
    relationships: list[RelationshipInfo]


class DatabaseSchemaResponse(BaseModel):
    tables: list[TableInfo]
    relationships: list[RelationshipInfo]
