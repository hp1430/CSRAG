from pydantic import BaseModel, Field, ConfigDict

class PDFSection(BaseModel):
    model_config = ConfigDict(frozen=True)

    title: str = Field(..., description="The title of the PDF section.")
    content: str = Field(..., description="The content of the PDF section.")

class ParsedPDF(BaseModel):
    model_config = ConfigDict(frozen=True)

    sections: list[PDFSection] = Field(..., description="A list of sections extracted from the PDF.")
    raw_text: str = Field(..., description="The raw text extracted from the PDF.")
    source: str = Field(..., description="The source of the PDF, e.g., file path or URL.")