"""Compatibility imports for the model backend and round validation."""

from vlm.followup_backend import QwenBackend as QwenBackend
from vlm.followup_validation import (
    select_validation as select_validation,
    detection_breakdown as detection_breakdown,
    validation_scores as validation_scores,
    validation_binding as validation_binding,
    read_validation_cache as read_validation_cache,
    validate_round as validate_round,
)
