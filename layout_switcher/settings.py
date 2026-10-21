"""Environment-backed settings shared by the service and homework tools."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Local defaults; environment variables override matching field names."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore", frozen=True)

    database_url: str = "postgresql://homework:homework@localhost:5432/homework"
    homework_api_url: str = "http://localhost:18000"
    pushgateway_url: str = "http://localhost:9091"
