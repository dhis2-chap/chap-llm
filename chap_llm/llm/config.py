"""Configuration for the LLM client."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlparse

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator


class LLMConfig(BaseModel):
    """Where and how to call the LLM.

    PRIVACY RULE (team decision 2026-11-25)
    - Production: the LLM runs only on a host the deployer controls (for example a
      local Ollama server). ``base_url`` must point to such a host, and the deployer
      is responsible for where it runs.
    - Development: a local Ollama server, or Claude through Anthropic's
      OpenAI-compatible endpoint. Claude only with example or synthetic data, never
      real country data.

    Switching backend, or going from development to production, is a config change.

    ``temperature=0`` reduces variation but does NOT guarantee the same text for the
    same facts. The output check protects the numbers, not the temperature.
    """

    base_url: str
    model: str
    api_key: SecretStr | None = None  # None for Ollama. SecretStr keeps it out of repr and logs.
    connect_timeout: float = Field(default=5.0, gt=0)  # a server that is down fails fast
    read_timeout: float = Field(default=120.0, gt=0)  # a local CPU server may need a while to load the model
    temperature: float | None = 0.0  # None = not sent. Some models (newer Claude) reject the parameter.
    # JSON Schema of the reply. None = not sent. When set, the server is asked to return only
    # JSON that fits it (response_format json_schema, strict). Ollama, vLLM, llama.cpp and
    # Claude's OpenAI-compatible endpoint accept this form.
    response_schema: dict | None = None
    max_tokens: int = Field(default=1024, gt=0)  # always sent: the Anthropic endpoint requires it
    max_retries: int = Field(default=0, ge=0)  # retries only on HTTP 429, 503 and 529
    retry_delay: float = Field(default=2.0, ge=0)  # seconds to wait between retries
    trusted_hosts: list[str] = Field(default_factory=list)  # for example Docker service names like "ollama"

    @field_validator("base_url")
    @classmethod
    def _base_url_has_a_host(cls, value: str) -> str:
        if not urlparse(value).hostname:
            raise ValueError("base_url must include a host, for example http://localhost:11434/v1")
        return value.rstrip("/")

    @model_validator(mode="after")
    def _key_only_over_https_or_trusted_host(self) -> LLMConfig:
        if self.api_key is not None and not self.is_trusted_host() and urlparse(self.base_url).scheme != "https":
            raise ValueError("An api_key is only sent over https, or to a local or trusted host.")
        return self

    @property
    def host(self) -> str:
        return urlparse(self.base_url).hostname or ""

    def is_trusted_host(self) -> bool:
        """True for a loopback host or a host listed in ``trusted_hosts``. Nothing else."""
        host = self.host.lower()
        if host == "localhost" or host in (h.lower() for h in self.trusted_hosts):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback  # 127.0.0.0/8 and ::1
        except ValueError:
            return False  # a name that is not an IP address: no DNS lookups
