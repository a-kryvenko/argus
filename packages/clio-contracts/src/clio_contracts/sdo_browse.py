"""Display images from NASA's AIA browse products, separate from scientific FITS."""
import re

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from clio_contracts.observationcatalog import SDO_BROWSE_CHANNEL_IDS

SIZES = (128, 256, 512, 1024, 2048, 4096)
_CHANNEL_PATTERN = '(?:' + '|'.join(map(re.escape, SDO_BROWSE_CHANNEL_IDS)) + ')'
ASSET_PATTERN = r'\d{10}_' + _CHANNEL_PATTERN + r'_[0-9a-f]{64}'
IMAGE_PATTERN = ASSET_PATTERN + r'_(128|256|512|1024|2048|4096)\.(jpg|webp)'
CACHE_CONTROL = 'public, max-age=31536000, immutable'


class SDOBrowseImage(BaseModel):
    model_config = ConfigDict(extra='forbid')
    channel: str = Field(pattern=f'^{_CHANNEL_PATTERN}$')
    asset_id: str = Field(pattern='^' + ASSET_PATTERN + '$')
    captured_at: AwareDatetime | None
    source_updated_at: AwareDatetime | None = None
    urls: dict[str, str] = Field(default_factory=dict)


class SDOBrowseCatalog(BaseModel):
    model_config = ConfigDict(extra='forbid')
    images: list[SDOBrowseImage]
