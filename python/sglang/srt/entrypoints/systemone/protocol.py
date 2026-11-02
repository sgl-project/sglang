"""Pydantic models for the System One decision API.

Follows the published System One OpenAPI 0.2.0 request and response shapes:
a state, a map of noul, choice, and score questions keyed by caller ids, and
one answer per question id. Nemotron also has a checkpoint-specific body for
`/v1/decisions`, with limits checked against the served checkpoint.
"""

from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema, WithJsonSchema

from sglang.srt.entrypoints.openai.protocol import (
    DecisionChoiceQuestion,
    DecisionImage,
    DecisionOption,
    DecisionRequest,
    DecisionScoreQuestion,
    DecisionText,
    DecisionYesNoQuestion,
    RequiredDecisionText,
    check_option_names,
    is_blank_decision_text,
)

# The documented maximum. Options beyond 26 get two-letter labels, checked per request.
MAX_CHOICE_OPTIONS = 255
# Levels are labeled 0 to 9, so at most 10.
MAX_SCORE_LEVELS = 10


class _Question(BaseModel):
    # Misspelled keys inside a question would otherwise answer a different question.
    model_config = ConfigDict(extra="forbid")

    instructions: Optional[DecisionText] = None


class SystemOneNoulCriteria(BaseModel):
    model_config = ConfigDict(extra="forbid")

    true: Optional[DecisionText] = None
    false: Optional[DecisionText] = None


class SystemOneNoulQuestion(_Question):
    type: Literal["noul"]
    criteria: Optional[SystemOneNoulCriteria] = None

    @model_validator(mode="after")
    def _asks_something(self):
        criteria = self.criteria or SystemOneNoulCriteria()
        if all(
            is_blank_decision_text(value)
            for value in (self.instructions, criteria.true, criteria.false)
        ):
            raise ValueError(
                "a noul question needs instructions or a true or false "
                "description to decide on"
            )
        return self


class SystemOneChoiceQuestion(_Question):
    type: Literal["choice"]
    criteria: Dict[str, Optional[DecisionText]] = Field(
        min_length=1, max_length=MAX_CHOICE_OPTIONS
    )

    @field_validator("criteria")
    @classmethod
    def _option_names_distinct(cls, criteria):
        check_option_names(criteria)
        return criteria


class SystemOneScoreQuestion(_Question):
    type: Literal["score"]
    criteria: List[RequiredDecisionText] = Field(
        min_length=1, max_length=MAX_SCORE_LEVELS
    )


SystemOneQuestion = Annotated[
    Union[SystemOneNoulQuestion, SystemOneChoiceQuestion, SystemOneScoreQuestion],
    Field(discriminator="type"),
]


class SystemOneRequest(BaseModel):
    # Unknown top-level fields are ignored, as the published schema allows.
    state: DecisionText
    # SGLang extension, using the native chat image format or its url alone.
    images: List[DecisionImage] = Field(default_factory=list)
    model: str
    questions: Dict[str, SystemOneQuestion] = Field(min_length=1)
    # SGLang extension, for chat templates whose reasoning toggle needs a kwarg.
    chat_template_kwargs: Dict[str, Any] = Field(default_factory=dict)

    read_kwargs: Optional[Dict[str, Any]] = Field(
        default=None, description="Model-specific options for decision reads."
    )

    # /v1/decisions fields, which would change the answers if honored or ignored.
    # Declared only to refuse them by name, and hidden from the schema.
    temperature: SkipJsonSchema[Any] = None
    prompt_format_version: SkipJsonSchema[Any] = None
    return_prompt_token_ids: SkipJsonSchema[Any] = None

    # StartLux-Decision read-out controls, which only a lodestar checkpoint honors.
    none_check: Optional[bool] = None
    allow_none: Optional[bool] = None

    # The AutoThink thought loop, which this one-pass route does not run. Declared to
    # refuse them by name: silently ignoring them would answer without the thought the
    # caller asked for. Hidden from the schema until a route serves them.
    think_mode: SkipJsonSchema[Any] = None
    gate: SkipJsonSchema[Any] = None
    think_budget: SkipJsonSchema[Any] = None
    mix: SkipJsonSchema[Any] = None
    return_details: SkipJsonSchema[Any] = None
    return_thought: SkipJsonSchema[Any] = None

    @field_validator("temperature", "prompt_format_version", "return_prompt_token_ids")
    @classmethod
    def _refuse_decisions_fields(cls, value, info: ValidationInfo):
        if value is not None:
            raise ValueError(
                f"{info.field_name} is not part of this API, use /v1/decisions for it"
            )
        return value

    @field_validator(
        "think_mode",
        "gate",
        "think_budget",
        "mix",
        "return_details",
        "return_thought",
    )
    @classmethod
    def _refuse_thought_fields(cls, value, info: ValidationInfo):
        if value is not None:
            raise ValueError(
                f"{info.field_name} asks for the thought loop of an AutoThink "
                "checkpoint, which this route does not run: it reads one answer and "
                "generates nothing. Run the checkpoint's own protocol layer against "
                "this server for a thought, or leave the field out for the one-pass "
                "answer"
            )
        return value


class NemotronDecisionChoiceQuestion(SystemOneChoiceQuestion):
    instructions: Any = Field(...)
    criteria: Dict[str, Any] = Field(min_length=2)


class NemotronDecisionScoreQuestion(SystemOneScoreQuestion):
    instructions: Any = Field(...)
    criteria: List[Any] = Field(min_length=2)


class NemotronDecisionNoulQuestion(SystemOneNoulQuestion):
    instructions: Any = Field(...)


class NemotronDecisionRequest(SystemOneRequest):
    model_config = ConfigDict(extra="forbid")
    state: Any
    # Sidecar limits are checked against the served model before tokenization.
    questions: Dict[
        str,
        Annotated[
            Union[
                NemotronDecisionNoulQuestion,
                NemotronDecisionChoiceQuestion,
                NemotronDecisionScoreQuestion,
            ],
            Field(discriminator="type"),
        ],
    ] = Field(min_length=1)
    # Captured so serving rejects unsupported execution modes with HTTP 400.
    packing: SkipJsonSchema[Any] = None
    long_mode: Annotated[
        Any,
        WithJsonSchema(
            {
                "anyOf": [
                    {"const": "full", "type": "string"},
                    {"type": "null"},
                ],
                "default": None,
            }
        ),
    ] = None
    assets: Annotated[
        Optional[Dict[str, Any]],
        WithJsonSchema(
            {
                "anyOf": [
                    {
                        "type": "object",
                        "maxProperties": 0,
                        "additionalProperties": False,
                    },
                    {"type": "null"},
                ],
                "default": None,
            }
        ),
    ] = None

    @field_validator("assets")
    @classmethod
    def _reject_non_empty_assets(cls, value):
        if value:
            raise ValueError("assets are not supported by this model")
        return value


class NemotronDecisionsChoiceQuestion(DecisionChoiceQuestion):
    options: List[DecisionOption] = Field(min_length=2)


class NemotronDecisionsScoreQuestion(DecisionScoreQuestion):
    levels: List[RequiredDecisionText] = Field(min_length=2)


class NemotronDecisionsRequest(DecisionRequest):
    input: Any
    questions: List[
        Annotated[
            Union[
                NemotronDecisionsChoiceQuestion,
                NemotronDecisionsScoreQuestion,
                DecisionYesNoQuestion,
            ],
            Field(discriminator="type"),
        ]
    ] = Field(min_length=1)


class SystemOneNoulAnswer(BaseModel):
    type: Literal["noul"] = "noul"
    noul: float
    # Full-vocabulary probability of the answer labels, an SGLang extension.
    x_label_mass: Optional[float] = None


class SystemOneChoiceAnswer(BaseModel):
    type: Literal["choice"] = "choice"
    # Null only where the checkpoint abstains through its none candidate.
    choice: Optional[str] = None
    confidence: float
    probabilities: Dict[str, float]
    x_label_mass: Optional[float] = None
    # Share of the read-out that went to the extra "None of the above" candidate.
    none_probability: Optional[float] = None


class SystemOneScoreAnswer(BaseModel):
    type: Literal["score"] = "score"
    score: float
    confidence: float
    legend: Dict[str, Any]
    probabilities: Dict[str, float]
    x_label_mass: Optional[float] = None


class SystemOneUsage(BaseModel):
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt = 0


class SystemOneResponse(BaseModel):
    model: str
    answers: Dict[
        str, Union[SystemOneNoulAnswer, SystemOneChoiceAnswer, SystemOneScoreAnswer]
    ]
    usage: SystemOneUsage
