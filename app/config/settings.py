from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Process configuration loaded once from the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    app_name: str = "scrag"
    environment: str = "local"
    log_level: str = "INFO"
    database_url: str
    qdrant_url: str = "http://localhost:6333"
    csrag_qdrant_collection: str = Field(default="documents", alias="CSRAG_QDRANT_COLLECTION")
    csrag_search_k: int = Field(default=10, alias="CSRAG_SEARCH_K")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")
    csrag_embedding_model: str = Field(
        default="text-embedding-3-small",
        alias="CSRAG_EMBEDDING_MODEL",
    )
    csrag_decision_model: str = Field(default="gpt-6-luna", alias="CSRAG_DECISION_MODEL")
    csrag_generation_model: str = Field(
        default="gpt-6.3-astra",
        alias="CSRAG_GENERATION_MODEL",
    )
    csrag_rewrite_model: str = Field(
        default="gpt-6.3-astra",
        alias="CSRAG_REWRITE_MODEL",
    )
    csrag_grade_correct_threshold: float = Field(
        default=0.7,
        alias="CSRAG_GRADE_CORRECT_THRESHOLD",
    )
    csrag_grade_incorrect_threshold: float = Field(
        default=0.3,
        alias="CSRAG_GRADE_INCORRECT_THRESHOLD",
    )
    csrag_sentence_keep_threshold: float = Field(
        default=0.5,
        alias="CSRAG_SENTENCE_KEEP_THRESHOLD",
    )
    csrag_utility_threshold: float = Field(default=0.5, alias="CSRAG_UTILITY_THRESHOLD")
    csrag_pdf_max_pages: int = Field(default=500, alias="CSRAG_PDF_MAX_PAGES")
    csrag_pdf_max_file_size_mb: int = Field(default=50, alias="CSRAG_PDF_MAX_FILE_SIZE_MB")
    csrag_pdf_do_ocr: bool = Field(default=False, alias="CSRAG_PDF_DO_OCR")
    csrag_chunk_size_words: int = Field(default=600, alias="CSRAG_CHUNK_SIZE_WORDS")
    csrag_chunk_overlap_words: int = Field(default=100, alias="CSRAG_CHUNK_OVERLAP_WORDS")
    temporal_host: str = Field(default="localhost:7233", alias="TEMPORAL_HOST")
    temporal_namespace: str = Field(default="default", alias="TEMPORAL_NAMESPACE")
    temporal_task_queue: str = Field(default="pdf-parsing", alias="TEMPORAL_TASK_QUEUE")

    @field_validator("database_url")
    @classmethod
    def database_url_is_postgres(cls, value: str) -> str:
        if value.startswith("postgresql://") or value.startswith("postgresql+psycopg://"):
            return value
        raise ValueError("database_url must be a PostgreSQL URL")

    @field_validator("qdrant_url")
    @classmethod
    def qdrant_url_is_http(cls, value: str) -> str:
        if value.startswith("http://") or value.startswith("https://"):
            return value
        raise ValueError("qdrant_url must be an HTTP URL")

    @field_validator("csrag_pdf_max_pages")
    @classmethod
    def pdf_max_pages_is_positive(cls, value: int) -> int:
        if value > 0:
            return value
        raise ValueError("csrag_pdf_max_pages must be greater than 0")

    @field_validator("csrag_pdf_max_file_size_mb")
    @classmethod
    def pdf_max_file_size_mb_is_positive(cls, value: int) -> int:
        if value > 0:
            return value
        raise ValueError("csrag_pdf_max_file_size_mb must be greater than 0")

    @field_validator("csrag_chunk_size_words")
    @classmethod
    def chunk_size_words_is_positive(cls, value: int) -> int:
        if value > 0:
            return value
        raise ValueError("csrag_chunk_size_words must be greater than 0")

    @field_validator("csrag_chunk_overlap_words")
    @classmethod
    def chunk_overlap_words_is_non_negative(cls, value: int) -> int:
        if value >= 0:
            return value
        raise ValueError("csrag_chunk_overlap_words must be greater than or equal to 0")

    @field_validator("csrag_search_k")
    @classmethod
    def search_k_is_positive(cls, value: int) -> int:
        if value > 0:
            return value
        raise ValueError("csrag_search_k must be greater than 0")

    @field_validator(
        "csrag_grade_correct_threshold",
        "csrag_grade_incorrect_threshold",
        "csrag_sentence_keep_threshold",
        "csrag_utility_threshold",
    )
    @classmethod
    def threshold_is_probability(cls, value: float) -> float:
        if 0.0 <= value <= 1.0:
            return value
        raise ValueError("threshold must be between 0.0 and 1.0")
