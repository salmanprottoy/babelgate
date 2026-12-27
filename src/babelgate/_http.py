"""Shared HTTP utilities with cross-host Authorization-stripping redirects."""

from __future__ import annotations

import urllib.parse
import urllib.request
from typing import Any


class AuthStrippingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip ``Authorization`` headers when an HTTP redirect changes the target host."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        old_host = urllib.parse.urlsplit(req.full_url).netloc.casefold()
        new_host = urllib.parse.urlsplit(newurl).netloc.casefold()
        if old_host != new_host:
            redirected.remove_header("Authorization")
            redirected.unredirected_hdrs.pop("Authorization", None)
        return redirected


def safe_urlopen(request: urllib.request.Request, *, timeout: float = 60.0) -> Any:
    """Open ``request`` using a redirect handler that strips auth on cross-host hops."""
    opener = urllib.request.build_opener(AuthStrippingRedirectHandler())
    return opener.open(request, timeout=timeout)
