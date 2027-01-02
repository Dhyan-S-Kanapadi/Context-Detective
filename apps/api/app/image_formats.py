"""Image formats explicitly supported by production upload and evidence paths.

Pass the format allowlist to Pillow before opening untrusted bytes, not only
after a decoder plugin has already processed them.
"""
from types import MappingProxyType

SUPPORTED_IMAGE_MEDIA = MappingProxyType({
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
})
SUPPORTED_IMAGE_FORMATS = tuple(SUPPORTED_IMAGE_MEDIA)
