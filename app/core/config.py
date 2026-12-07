
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    APP_NAME: str = "TechDocs AI"
    DEBUG: bool = True

    QDRANT_URL: str = ""
    QDRANT_API_KEY: str = ""

    LLM_API_KEY: str = ""

    API_V1_PREFIX: str = "/api/v1"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
