from typing import List

from pydantic import BaseModel, Field


class Metadata(BaseModel):
    document_type: str = Field(description="Type of document (e.g., markdown, diagram, python)")
    file_name: str = Field(description="Name of the file")
    topic: str = Field(default="", description="Topic of the document (e.g., prompt engineering)")
    keywords: List[str] = Field(default_factory=list, description="List of keywords or phrases for search")


class Component(BaseModel):
    name: str = Field(description="Component name")
    purpose: str = Field(description="Component purpose")
    properties: List[str] = Field(description="Component properties")
    methods: List[str] = Field(description="Component relationships with other components")
    relations: List[str] = Field(description="Component relationships with other components")


class Diagram(BaseModel):
    name: str = Field(description='Diagram name')
    metadata: Metadata = Field(
        description='Document metadata')
    description: str = Field(description='Detailed description of diagram')
    components: List[Component] = Field(description='List of components displayed on the diagram')
    plant_uml: str = Field(description='Diagram description in PlantUML notation')


class DocumentMetadata(BaseModel):
    metadata: Metadata = Field(description='Document metadata.')


class PythonCode(BaseModel):
    metadata: Metadata = Field(description='Document metadata')
    name: str = Field(description='Python module name')
    description: str = Field(description='Detailed description of Python module')
    components: List[Component] = Field(description='List of components displayed on the diagram')
    plant_uml: str = Field(description='Create a diagram of this module in PlantUML notation')
