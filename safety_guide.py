"""Safe, non-harmful guidance for the farmer when an animal enters the farm.

General advice based on public advisories by Karnataka forest officials and on guidance from
conservation groups. It is not a substitute for the local forest range office.
"""

NOTICE = "Your life and your family's lives come first. Never go out to fight or chase a wild animal."

ALERT_STEPS = [
    "Stay inside or somewhere safe. Look at the screen or the phone alert to see which animal it is and where. Do not walk towards it, and do not go out alone, especially at night.",
    "Count everyone. Keep children and elderly people indoors and call any workers back from the field.",
    "Let the siren and the lights do their work. Switch on the house and yard lights. Do not walk up to the animal to \"help\" the siren.",
    "Call the forest department helpline and tell them the animal, the place, how many animals and the time. Warn your neighbours too.",
    "Do not post photos or videos of the animal. Crowds gather and it can make things worse.",
    "Wait for the forest staff to say it is safe before you go out. If the animal looks hurt, do not approach it.",
    "Afterwards, save photos, times and damage records. The Incidents page is your record for compensation claims.",
]

# group name -> (card title, tips)
GROUPS = {
    "elephant": ("Elephants", [
        "Stay indoors or in a strong building and keep everyone together.",
        "Do not chase it, and do not throw stones or burst firecrackers. Forest officials advise calling them instead, and animals soon get used to crackers.",
        "If you meet one: stop, stay calm, do not shout or run, and do not shine a light straight at its eyes. Leave a clear path so it can walk away by itself.",
        "A herd with calves is the most dangerous. Stay far away.",
    ]),
    "big_cat": ("Tigers, leopards and other big cats", [
        "Stay indoors. If you meet one, keep at least 10 metres away and move off slowly. Do not run, crouch or hide, and do not tease it.",
        "Put cattle, goats and pets in a strong closed shed. Keep dogs indoors.",
        "Do not go out alone, especially at dawn and dusk. Go in a group.",
        "Do not post photos or videos. Call the forest department.",
    ]),
    "crop_raider": ("Wild boar, deer and monkeys", [
        "These animals mostly damage crops, but a wild boar that is cornered or hurt can charge with its tusks. Do not corner it.",
        "Scare them from a safe distance with lights and alarms, from a house, a gate or a watch hut.",
        "Change your deterrents every two to three weeks, because animals get used to one method.",
        "If they keep coming back, ask the forest department about fences, trenches or bio-fences.",
    ]),
    "other": ("Other wild animals", [
        "Keep a safe distance and stay indoors. Do not approach, chase or feed the animal.",
        "Keep livestock and pets in a closed shed.",
        "Call the forest department and tell them the animal, the place and the time.",
    ]),
}

ANIMAL_GROUP = {
    "elephant": "elephant",
    "tiger": "big_cat", "leopard": "big_cat", "lion": "big_cat", "cheetah": "big_cat",
    "wild boar": "crop_raider", "deer": "crop_raider", "monkey": "crop_raider",
}

try:                                                  # animals added in custom_animals.json can choose their advice group
    import json
    from pathlib import Path
    _p = Path(__file__).resolve().parent / "custom_animals.json"
    if _p.exists():
        for _name, _group in json.loads(_p.read_text(encoding="utf-8")).get("guide_group", {}).items():
            if _group in GROUPS:
                ANIMAL_GROUP[str(_name).strip().lower()] = _group
except Exception:
    pass

NEVER = [
    "Never use guns, traps, poison or home-made electric wires. They can kill people and animals, and harming protected wildlife can be an offence under Indian wildlife law. Check the exact rules with the forest department.",
    "Never chase, corner or surround an animal, and never gather a crowd.",
    "Never go out alone at night to look at the animal.",
    "Never approach an animal that looks hurt.",
]

PREVENT = [
    ("Fences", "Ask the forest department about low-voltage solar fences, trenches and bio-fences such as agave or thorny shrubs."),
    ("Lights and alarms", "Use motion lights and alarms along the paths animals use, and move them now and then."),
    ("Smell repellents", "Chilli, garlic and neem on the boundary rows. Renew every week and after rain."),
    ("Nets", "Use nets over fruit, vegetables and young plants against monkeys and birds."),
    ("A clean farm", "Do not leave garbage, meat waste or ripe fallen fruit in the open, and store grain securely."),
    ("Livestock", "Keep cattle, goats and pets in strong closed sheds at night, and keep farm dogs."),
    ("Neighbours", "Watch together with neighbours and share alerts."),
    ("Records", "Keep photos, times and damage records for compensation. Your Incidents page helps."),
]

SOURCES_NOTE = ("General advice based on public advisories by Karnataka forest officials and on guidance from "
                "conservation groups. Ask your local forest range office for the rules and help in your area.")


def group_of(animal):
    return ANIMAL_GROUP.get(str(animal).strip().lower(), "other")


def advice_for(animal):
    """Short advice for one animal: {'title': ..., 'tips': [...]}"""
    title, tips = GROUPS[group_of(animal)]
    return {"title": title, "tips": tips}


def short_tip(animal):
    """One short sentence for the live alert feed."""
    g = group_of(animal)
    return {
        "elephant": "Stay indoors, do not chase it or use crackers, and call the forest department.",
        "big_cat": "Stay indoors, keep animals in a closed shed, do not go out alone, and call the forest department.",
        "crop_raider": "Scare it from a safe distance with lights and alarms. Do not corner it.",
        "other": "Keep a safe distance, stay indoors and call the forest department.",
    }[g]