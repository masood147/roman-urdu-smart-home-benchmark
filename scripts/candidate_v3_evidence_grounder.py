"""Explicit lexical-evidence grounding for candidate v3."""

from __future__ import annotations

import re


LOCATION_ALIASES = {
    "living_room": ("living room", "livingroom"), "bedroom": ("bedroom", "bed room"),
    "kitchen": ("kitchen",), "dining_room": ("dining room", "diningroom"), "study": ("study",),
    "hallway": ("hallway",), "garage": ("garage",), "patio": ("patio",),
    "main_entrance": ("main entrance", "mainentrance"), "back_entrance": ("back entrance", "backentrance"),
}
DEVICE_ALIASES = {"smart_plug":("smart plug","smartplug"),"air_conditioner":("air conditioner","ac"),"door_lock":("door lock","doorlock")}
ACTION_PATTERNS = (
    ("set_brightness", r"\b(?:brightness|roshni)\b"), ("set_speed", r"\b(?:speed|raftar)\b"),
    ("set_position", r"\bposition\b"), ("set_temperature", r"\b(?:temperature|temp)\b"),
    ("set_mode", r"\bmode\b"), ("set_volume", r"\b(?:volume|awaz)\b"), ("set_channel", r"\bchannel\b"),
    ("start_recording", r"(?:recording\s*start|start\s*recording|recording\s*shuru)"),
    ("stop_recording", r"(?:recording\s*stop|stop\s*recording|recording\s*rok)"),
    ("turn_on", r"\bon\b|\bchalao\b"), ("turn_off", r"\boff\b"),
    ("unlock", r"\bunlock\b"), ("lock", r"\block\b"), ("open", r"\b(?:open|kholo)\b"),
    ("close", r"\bclose\b"), ("play", r"\bplay\b"), ("pause", r"\bpause\b"),
)


def explicit_location(text: str) -> str:
    normalized = text.casefold()
    for label, aliases in LOCATION_ALIASES.items():
        if any(alias in normalized for alias in aliases): return label
    return ""


def explicit_action(text: str, predicted_device: str) -> str:
    normalized = text.casefold()
    for alias in DEVICE_ALIASES.get(predicted_device, (predicted_device.replace("_", " "),)):
        normalized = normalized.replace(alias, " ")
    for label, pattern in ACTION_PATTERNS:
        if re.search(pattern, normalized): return label
    return ""
