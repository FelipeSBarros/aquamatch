import os
from dataclasses import dataclass
from typing import Optional
from dotenv import find_dotenv, load_dotenv


def load_env() -> None:
    """Load the ``.env`` of the working folder (or its parents) and then the
    one found from the package folder, which only fills in what is missing.

    With an editable install the second is AquaMatch's own ``.env``, not that
    of the project being run. Variables already set are never replaced."""
    load_dotenv(find_dotenv(usecwd=True))
    load_dotenv()


load_env()


@dataclass
class SentinelCredentials:
    sh_client_id: Optional[str] = None
    sh_client_secret: Optional[str] = None
    dataspace_access_key: Optional[str] = None
    dataspace_secret_key: Optional[str] = None
    sh_base_url: str = "https://sh.dataspace.copernicus.eu"
    sh_token_url: str = (
        "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
        "protocol/openid-connect/token"
    )

    @classmethod
    def from_env(cls) -> "SentinelCredentials":
        return cls(
            sh_client_id=os.getenv("SH_CLIENT_ID"),
            sh_client_secret=os.getenv("SH_CLIENT_SECRET"),
            dataspace_access_key=os.getenv("DATASPACE_ACCESS_KEY"),
            dataspace_secret_key=os.getenv("DATASPACE_SECRET_KEY"),
        )
