"""A small HTTP client for the backend API, so the page itself has no HTTP details."""
import httpx


class ApiError(Exception):
    """Something the user should see as a short message."""


class NotFound(ApiError):
    pass


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 180.0, transport=None):
        """timeout: a backtest turn can take up to a minute; transport: tests pass a fake server."""
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def _call(self, method: str, path: str, **kwargs):
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TimeoutException:
            raise ApiError("The server took too long to answer. Please try again.") from None
        except httpx.TransportError:
            raise ApiError("Cannot reach the backend. It may still be starting: please try again in a minute.") from None
        if response.status_code < 400:
            return response.json()
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = None
        if response.status_code == 404:
            raise NotFound(detail if isinstance(detail, str) else "Not found.")
        if response.status_code == 422:
            raise ApiError("That request was not valid. Please shorten or rephrase your message.")
        raise ApiError(detail if isinstance(detail, str) else "Something went wrong. Please try again later.")

    def health(self) -> dict:
        return self._call("GET", "/health")

    def predict(self) -> dict:
        return self._call("GET", "/predict")

    def chat(self, message: str, conversation_id: str | None = None) -> dict:
        body = {"message": message}
        if conversation_id:
            body["conversation_id"] = conversation_id
        return self._call("POST", "/chat", json=body)

    def confirm(self, conversation_id: str, draft_id: str) -> dict:
        return self._call("POST", f"/conversations/{conversation_id}/drafts/{draft_id}/confirm")

    def conversation(self, conversation_id: str) -> dict:
        return self._call("GET", f"/conversations/{conversation_id}")

    def report(self, report_id: str) -> dict:
        return self._call("GET", f"/reports/{report_id}")
