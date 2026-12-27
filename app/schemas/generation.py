from pydantic import BaseModel, ConfigDict


class GeneratedAnswer(BaseModel):
    
    model_config = ConfigDict(extra="ignore")

    answer: str
    abstained: bool