"""Validation and provenance for LDN planning inputs."""

import hashlib
import json


def area_checksum(geojson):
    """Hash an AOI GeoJSON geometry for planning-input provenance."""
    if geojson is None:
        return None
    geometry = json.dumps(geojson, sort_keys=True, allow_nan=False)
    return hashlib.sha256(geometry.encode("utf-8")).hexdigest()
