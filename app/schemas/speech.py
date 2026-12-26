from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from app.core.catalog import MAX_ACTIVE_MODIFIERS, ROLES, Normalization


class SpeechRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description="Uzbek text. See `/v1/capabilities` for the list of supported sound tags.",
    )
    voice: str = Field(description="Choose a voice ID from `/v1/voices`.")
    role: str = Field(json_schema_extra={"enum": list(ROLES)})
    manner: str = Field(
        description="Choose one of the `manners` listed for this role in `/v1/capabilities`."
    )
    serious: bool = Field(
        description="Give `narrator` a serious tone when `manner` is `article` or `news`."
    )
    hesitant: bool = Field(
        description="Add hesitations for `assistant`. Incompatible with the `serious` manner."
    )
    normalize: Normalization | None = Field(
        description="Text normalization mode. Set to `null` to disable normalization."
    )

    @field_validator("role")
    @classmethod
    def validate_role(cls, role: str) -> str:
        if role not in ROLES:
            raise PydanticCustomError(
                "invalid_request",
                "Choose a role from /v1/capabilities.",
                {"field": "role", "allowed": list(ROLES)},
            )
        return role

    @model_validator(mode="after")
    def validate_combination(self) -> Self:
        role = ROLES[self.role]
        if self.manner not in role.manners:
            raise PydanticCustomError(
                "invalid_combination",
                "Choose a valid 'manner' for the '{role}' role.",
                {"role": self.role, "field": "manner", "allowed": role.manners},
            )
        if self.serious + self.hesitant > MAX_ACTIVE_MODIFIERS:
            field = "serious" if self.manner in role.hesitant else "hesitant"
            raise PydanticCustomError(
                "invalid_combination",
                "Enable only one of 'serious' and 'hesitant'.",
                {"field": field, "allowed": [False]},
            )
        for field, enabled, allowed in (
            ("serious", self.serious, role.serious),
            ("hesitant", self.hesitant, role.hesitant),
        ):
            if enabled and self.manner not in allowed:
                raise PydanticCustomError(
                    "invalid_combination",
                    "For the '{role}' role, you can enable '{field}' only when 'manner' is {choices}."
                    if allowed
                    else "The '{role}' role does not support '{field}'.",
                    {
                        "field": field,
                        "role": self.role,
                        "choices": " or ".join(repr(name) for name in allowed),
                        "allowed": [False],
                    },
                )
        return self
