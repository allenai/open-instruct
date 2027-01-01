#!/usr/bin/env python3
"""oi_count_labels.py ANNOTATIONS_DIR RULES_DIR: the counting label (lower-case plural, as PixMo-Count's labels are)
for every Open Images class that is not excluded. Writes RULES_DIR/labels.json {class name: label} and prints it."""
import sys, csv, json, re
ann, rules = sys.argv[1:3]
ex = {n for k, v in json.load(open(rules + "/classes_excluded.json")).items() if k != "_note" for n in v}
names = [r[1] for r in csv.reader(open(ann + "/oidv7-class-descriptions-boxable.csv")) if r[0].startswith("/m/")]
OVERRIDE = {
    "Person": "people", "Fixed-wing aircraft": "airplanes", "Aircraft": "aircraft", "Cattle": "cows", "Goose": "geese", "Sheep": "sheep", "Fish": "fish",
    "Goldfish": "goldfish", "Deer": "deer", "Mouse": "mice", "Computer mouse": "computer mice", "Orange (fruit)": "oranges", "Lemon (plant)": "lemons",
    "Ball (Object)": "balls", "Jaguar (Animal)": "jaguars", "Bat (Animal)": "bats", "Drill (Tool)": "drills", "Pitcher (Container)": "pitchers",
    "Volleyball (Ball)": "volleyballs", "Organ (Musical Instrument)": "organs", "Rays and skates": "rays", "Common sunflower": "sunflowers",
    "Vehicle registration plate": "license plates", "Knife": "knives", "Kitchen knife": "kitchen knives", "Loveseat": "loveseats", "Shelf": "shelves",
    "Wolf": "wolves", "Leaf": "leaves", "Ox": "oxen", "Moths and butterflies": "butterflies", "Butterfly": "butterflies", "Canary": "canaries",
    "Strawberry": "strawberries", "Ostrich": "ostriches", "Lynx": "lynxes", "Fox": "foxes", "Box": "boxes", "Bus": "buses", "Torch": "torches",
    "Watch": "watches", "Peach": "peaches", "Sandwich": "sandwiches", "Submarine sandwich": "submarine sandwiches", "Couch": "couches", "Studio couch": "studio couches",
    "Bench": "benches", "Training bench": "training benches", "Wrench": "wrenches", "Brush": "brushes", "Toothbrush": "toothbrushes", "Radish": "radishes",
    "Squid": "squid", "Starfish": "starfish", "Jellyfish": "jellyfish", "Shellfish": "shellfish", "Tomato": "tomatoes", "Potato": "potatoes", "Mango": "mangoes",
    "Taco": "tacos", "Piano": "pianos", "Cello": "cellos", "Banjo": "banjos", "Sombrero": "sombreros", "Burrito": "burritos", "Rhinoceros": "rhinoceroses",
    "Hippopotamus": "hippopotamuses", "Octopus": "octopuses", "Isopod": "isopods", "Mechanical fan": "fans", "Ceiling fan": "ceiling fans",
    "Table tennis racket": "table tennis rackets", "Bicycle wheel": "bicycle wheels", "Wheel": "wheels", "Traffic light": "traffic lights", "Traffic sign": "traffic signs",
    "Stop sign": "stop signs", "Fire hydrant": "fire hydrants", "Parking meter": "parking meters", "Street light": "street lights", "Mobile phone": "mobile phones",
    "Corded phone": "corded phones", "Remote control": "remote controls", "Tin can": "cans", "Light bulb": "light bulbs", "Wine glass": "wine glasses",
    "Christmas tree": "Christmas trees", "Teddy bear": "teddy bears", "Polar bear": "polar bears", "Brown bear": "brown bears", "Red panda": "red pandas",
    "Sea lion": "sea lions", "Sea turtle": "sea turtles", "Harbor seal": "seals", "Blue jay": "blue jays", "Flying disc": "frisbees", "Cat furniture": "cat trees",
    "Dog bed": "dog beds", "Infant bed": "cribs", "Sofa bed": "sofa beds", "Bell pepper": "bell peppers", "Hot dog": "hot dogs", "Dice": "dice",
    "Ipod": "iPods", "Fax": "fax machines", "Sculpture": "sculptures", "Bronze sculpture": "bronze sculptures", "Bust": "busts", "Plastic bag": "plastic bags",
    "Picture frame": "picture frames", "Waste container": "trash cans", "Luggage and bags": "bags", "Tablet computer": "tablets", "Computer keyboard": "computer keyboards",
    "Computer monitor": "computer monitors", "Musical keyboard": "musical keyboards", "Golf cart": "golf carts", "Jet ski": "jet skis", "Segway": "Segways",
    "Cowboy hat": "cowboy hats", "Sun hat": "sun hats", "Bicycle helmet": "bicycle helmets", "Football helmet": "football helmets", "Football": "footballs",
    "Rugby ball": "rugby balls", "Golf ball": "golf balls", "Tennis ball": "tennis balls", "Cricket ball": "cricket balls", "Tennis racket": "tennis rackets",
    "Baseball bat": "baseball bats", "Billiard table": "billiard tables", "Coffee table": "coffee tables", "Coffee cup": "coffee cups", "Measuring cup": "measuring cups",
    "Mixing bowl": "mixing bowls", "Frying pan": "frying pans", "Cutting board": "cutting boards", "Serving tray": "serving trays", "Cake stand": "cake stands",
    "Wine rack": "wine racks", "Spice rack": "spice racks", "Pencil case": "pencil cases", "Pencil sharpener": "pencil sharpeners", "Ring binder": "ring binders",
    "Filing cabinet": "filing cabinets", "Bathroom cabinet": "bathroom cabinets", "Chest of drawers": "chests of drawers", "Hair dryer": "hair dryers",
    "Hand dryer": "hand dryers", "Soap dispenser": "soap dispensers", "Facial tissue holder": "tissue boxes", "Alarm clock": "alarm clocks", "Wall clock": "wall clocks",
    "Digital clock": "digital clocks", "Washing machine": "washing machines", "Sewing machine": "sewing machines", "Microwave oven": "microwave ovens",
    "Slow cooker": "slow cookers", "Pressure cooker": "pressure cookers", "Food processor": "food processors", "Waffle iron": "waffle irons", "Can opener": "can openers",
    "Bottle opener": "bottle openers", "Pizza cutter": "pizza cutters", "Paper cutter": "paper cutters", "Cocktail shaker": "cocktail shakers", "Punching bag": "punching bags",
    "Stationary bicycle": "exercise bikes", "Indoor rower": "rowing machines", "Balance beam": "balance beams", "Horizontal bar": "horizontal bars", "Picnic basket": "picnic baskets",
    "Flowerpot": "flowerpots", "Houseplant": "houseplants", "Pumpkin": "pumpkins", "Man": "men", "Woman": "women", "Goat": "goats", "Ambulance": "ambulances",
    "Snowplow": "snowplows", "Snowmobile": "snowmobiles", "Snowman": "snowmen", "Dinosaur": "dinosaurs", "Hedgehog": "hedgehogs", "Porcupine": "porcupines",
    "Caterpillar": "caterpillars", "Centipede": "centipedes", "Ladybug": "ladybugs", "Dragonfly": "dragonflies", "Bee": "bees", "Ant": "ants", "Tick": "ticks",
    "Spider": "spiders", "Scorpion": "scorpions", "Snail": "snails", "Worm": "worms", "Oyster": "oysters", "Lobster": "lobsters", "Crab": "crabs",
    "Seahorse": "seahorses", "Whale": "whales", "Dolphin": "dolphins", "Shark": "sharks", "Penguin": "penguins", "Turkey": "turkeys", "Chicken": "chickens",
    "Monkey": "monkeys", "Donkey": "donkeys", "Mule": "mules", "Bull": "bulls", "Pig": "pigs", "Key": "keys", "Toy": "toys", "Doll": "dolls",
    "Lily": "lilies", "Cherry": "cherries", "Pastry": "pastries", "Candle": "candles", "Axe": "axes", "Harp": "harps", "Missile": "missiles",
}
def plural(n):
    if n in OVERRIDE: return OVERRIDE[n]
    w = re.sub(r"\s*\(.*\)", "", n).lower()
    if re.search(r"(s|x|z|ch|sh)$", w): return w + "es"
    if re.search(r"[^aeiou]y$", w): return w[:-1] + "ies"
    return w + "s"
lab = {n: plural(n) for n in sorted(names) if n not in ex}
json.dump(lab, open(rules + "/labels.json", "w"), indent=0, sort_keys=True)
print(len(lab), "classes")
print("; ".join("%s>%s" % (k, v) if v != k.lower() + "s" else v for k, v in lab.items()))
