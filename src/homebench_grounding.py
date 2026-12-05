"""Conservative text evidence for singleton operations in explicit command clauses."""

import re

LOCATIONS = {
    "living_room": ("living room", "drawing room", "livingroom"),
    "bedroom": ("bedroom", "bed room", "sone walay kamray"),
    "kitchen": ("kitchen", "rasoi"),
    "dining_room": ("dining", "dining room", "khanay ke kamray", "khanay walay kamray"),
    "study": ("study", "study room"), "hallway": ("hallway", "raahdari"),
    "garage": ("garage",), "patio": ("patio", "sehan"),
    "main_entrance": ("main entrance", "main gate", "samnay ke gate"),
    "back_entrance": ("back entrance", "back gate", "peechay ke gate", "peechay ke darwazay"),
}
DEVICES = {
    "light": ("light", "batti"), "fan": ("fan", "pankha", "pankhay"),
    "smart_plug": ("smart plug", "plug"), "curtain": ("curtain", "parda", "parde", "parday"),
    "air_conditioner": ("ac", "air conditioner"), "heater": ("heater",),
    "television": ("tv", "television"), "door_lock": ("door lock", "taala", "lock"),
    "camera": ("camera",), "thermostat": ("thermostat",), "speaker": ("speaker",),
}
ACTIONS = {
    "turn_on": ("on", "chala", "jala"), "turn_off": ("off", "band", "bujha"),
    "open": ("open", "khol"), "close": ("close", "band"),
    "lock": ("lock", "taala laga"), "unlock": ("unlock", "taala khol", "lock khol"),
    "start_recording": ("recording start", "recording shuru"),
    "stop_recording": ("recording stop", "recording rok"),
    "play": ("play", "music chala", "gaana chala"), "pause": ("pause", "music rok"),
    "set_brightness": ("brightness", "roshni"), "set_speed": ("speed", "raftaar", "number"),
    "set_position": ("position", "percent", "feesad"), "set_temperature": ("temperature", "degree"),
    "set_mode": ("mode",), "set_volume": ("volume", "awaz"), "set_channel": ("channel",),
}
SEPARATOR = re.compile(r"[,;]|\b(?:aur|phir|and|then)\b", re.IGNORECASE)
NUMBER = re.compile(r"(?<![\w-])-?\d+(?!\w)")


def includes(clause, terms):
    return any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", clause) for term in terms)


def action_matches(clause, action, kind):
    if not includes(clause, ACTIONS[action]):
        return False
    competitors = {
        "light": ("turn_on", "turn_off", "set_brightness"),
        "fan": ("turn_on", "turn_off", "set_speed"),
        "smart_plug": ("turn_on", "turn_off"),
        "curtain": ("open", "close", "set_position"),
        "air_conditioner": ("turn_on", "turn_off", "set_temperature", "set_mode"),
        "heater": ("turn_on", "turn_off", "set_temperature"),
        "television": ("turn_on", "turn_off", "set_volume", "set_channel"),
        "camera": ("turn_on", "turn_off", "start_recording", "stop_recording"),
        "thermostat": ("set_temperature",),
        "speaker": ("turn_on", "turn_off", "set_volume", "play", "pause"),
        "door_lock": ("lock", "unlock"),
    }
    if action == "unlock":
        return not includes(clause, ("taala laga",))
    if action == "play":
        return not includes(clause, ("pause", "rok"))
    return not any(
        other != action and includes(clause, ACTIONS[other]) for other in competitors[kind]
    )


def evidence(operation, text, devices):
    """Return the supporting clause, or None when the evidence is missing or conflicting."""
    device = devices.get(operation["device_id"])
    action = operation["action"]
    if not device or action not in ACTIONS:
        return None
    location, kind = device["location"], device["device_type"]
    matches = []
    for clause in SEPARATOR.split(text.casefold()):
        if includes(clause, ("mat", "nahi", "nahin", "not", "dont", "don't")):
            continue
        places = {key for key, aliases in LOCATIONS.items() if includes(clause, aliases)}
        # A mode name such as "fan" inside an AC mode request is a parameter.
        names = {key for key, aliases in DEVICES.items() if includes(clause, aliases)}
        if action == "set_mode" and operation["parameters"].get("mode") == "fan":
            names.discard("fan")
        if places != {location} or names != {kind} or not action_matches(clause, action, kind):
            continue
        values = operation["parameters"].values()
        numerals = NUMBER.findall(clause)
        if all((numerals == [str(value)] if type(value) is int else includes(clause, (value.casefold(),)))
               for value in values):
            matches.append(clause.strip())
    return matches[0] if len(matches) == 1 else None
