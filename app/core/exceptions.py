"""Domain exceptions mapped to HTTP status codes in app/main.py."""


class AppError(Exception):
    status_code: int = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UnsupportedFileTypeError(AppError):
    status_code = 415


class FileTooLargeError(AppError):
    status_code = 413


class EmptyDocumentError(AppError):
    status_code = 422


class InvalidChunkingConfigError(AppError):
    status_code = 422


class NotFoundError(AppError):
    status_code = 404


class LLMError(AppError):
    status_code = 502
