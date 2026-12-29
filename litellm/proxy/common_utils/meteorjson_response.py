import meteorjson
from fastapi.responses import JSONResponse
from typing_extensions import override


class MeteorJSONResponse(JSONResponse):
    @override
    def render(self, content: object) -> bytes:
        return meteorjson.dumps(  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]  # proxy extra
            content,
            option=meteorjson.OPT_NON_STR_KEYS  # pyright: ignore[reportUnknownMemberType]  # proxy extra
            | meteorjson.OPT_SERIALIZE_NUMPY,  # pyright: ignore[reportUnknownMemberType]  # proxy extra
        )
