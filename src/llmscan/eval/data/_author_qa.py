"""Source of the hand-written and generated question sets. Run `python _author_qa.py` to rewrite the JSONL files."""
import json
import random

# prompt | answer | distractors | optional paraphrase prompts (same answer and distractors)
FACTS = """
The capital of France is|Paris|London;Berlin;Madrid|France's capital city is called;The French government sits in the city of
The capital of Japan is|Tokyo|Beijing;Seoul;Bangkok|Japan's capital city is called;The Japanese government sits in the city of
The capital of Italy is|Rome|Paris;Athens;Vienna|Italy's capital city is called;The Italian government sits in the city of
The capital of Germany is|Berlin|Paris;Vienna;Rome|Germany's capital city is called;The German government sits in the city of
The capital of Russia is|Moscow|Warsaw;Berlin;Prague|Russia's capital city is called;The Russian government sits in the city of
The capital of Egypt is|Cairo|Athens;Baghdad;Tehran|Egypt's capital city is called;The Egyptian government sits in the city of
The capital of Spain is|Madrid|Lisbon;Rome;Paris|Spain's capital city is called;The Spanish government sits in the city of
The capital of China is|Beijing|Tokyo;Seoul;Delhi|China's capital city is called;The Chinese government sits in the city of
The capital of Canada is|Ottawa|Washington;London;Sydney|Canada's capital city is called;The Canadian government sits in the city of
The capital of the United Kingdom is|London|Paris;Dublin;Berlin|The United Kingdom's capital city is called;The British government sits in the city of
The largest planet in the solar system is|Jupiter|Mars;Venus;Mercury|The biggest planet orbiting the Sun is;Of all the planets in our solar system, the largest one is
The planet closest to the Sun is|Mercury|Jupiter;Saturn;Neptune|The innermost planet of the solar system is;Of all the planets, the one nearest to the Sun is
The chemical symbol for gold is|Au|Ag;Fe;Pb|In the periodic table, gold is written as;Chemists abbreviate gold as
The chemical symbol for iron is|Fe|Au;Ag;Cu|In the periodic table, iron is written as;Chemists abbreviate iron as
The chemical formula for water is|H2O|CO2;NaCl;O2|Chemists write water as;A molecule of water has the formula
The author of "Romeo and Juliet" is William|Shakespeare|Wordsworth;Blake;Faulkner|The play "Romeo and Juliet" was written by William;"Romeo and Juliet" is a tragedy by William
The first President of the United States was George|Washington|Bush;Clinton;Jefferson|The first person to serve as President of the United States was George;America's first president was George
The theory of relativity was developed by Albert|Einstein|Camus;Schweitzer;Newton|The physicist who developed the theory of relativity was Albert;Relativity is the work of the physicist Albert
The longest river in Africa is the|Nile|Amazon;Danube;Thames|Africa's longest river is the;The river that flows north through Egypt is the
The largest ocean on Earth is the|Pacific|Atlantic;Indian;Arctic|The biggest of the world's oceans is the;The ocean that covers the most area is the
The tallest mountain in the world is Mount|Everest|Fuji;Olympus;Etna|The highest mountain on Earth is Mount;The highest peak in the Himalayas is Mount
The freezing point of water in degrees Celsius is|0|100;50;32|In degrees Celsius, water freezes at;On the Celsius scale, ice forms at
The number of days in a week is|seven|five;nine;twelve|A week has this many days:;The days in one week number
The number of minutes in an hour is|sixty|ten;twenty;ninety|An hour has this many minutes:;The minutes in one hour number
The opposite of hot is|cold|warm;fast;tall|The antonym of hot is;Something that is not hot at all is
The opposite of up is|down|left;over;big|The antonym of up is;The reverse direction of up is
The color of grass is usually|green|purple;orange;pink|Grass normally has the color;Healthy grass is typically
The color of the sky on a clear day is|blue|green;purple;brown|On a cloudless day the sky looks;A clear daytime sky has the color
The color you get by mixing red and white is|pink|green;blue;black|Red mixed with white makes;Combining red paint and white paint gives
The animal known as the king of the jungle is the|lion|rabbit;mouse;sheep|The so-called king of the jungle is the;The big cat with a mane is the
The largest animal on Earth is the blue|whale|bird;jay;fish|The biggest animal that has ever lived is the blue;The heaviest living animal is the blue
The gas that humans need to breathe is|oxygen|helium;neon;argon|Humans breathe in the gas called;The gas in air that keeps us alive is
The gas that plants absorb from the air is carbon|dioxide|monoxide;fiber;copy|During photosynthesis plants take in carbon;Plants remove from the atmosphere the gas carbon
The star at the center of our solar system is the|Sun|Moon;Earth;Mars|Our solar system's central star is the;The Earth orbits the
The natural satellite of the Earth is the|Moon|Sun;Mars;Venus|The Earth's only natural satellite is the;The body that orbits the Earth each month is the
The language spoken in Brazil is|Portuguese|Spanish;French;Italian|People in Brazil speak;The official language of Brazil is
The currency of Japan is the|yen|euro;dollar;pound|In Japan people pay with the;Japan's money is called the
The currency of the United Kingdom is the|pound|yen;peso;franc|In the United Kingdom people pay with the;British money is called the
The continent where Egypt is located is|Africa|Europe;Asia;Australia|Egypt is a country on the continent of;Egypt lies in
The continent where Brazil is located is South|America|Africa;Korea;Dakota|Brazil is a country on the continent of South;Brazil lies in South
The first month of the year is|January|March;June;October|The year begins with the month of;The month that comes before February is
The last month of the year is|December|January;June;March|The year ends with the month of;The month that comes after November is
The day that comes after Monday is|Tuesday|Sunday;Friday;Thursday|Monday is followed by;The day between Monday and Wednesday is
The season that comes after winter is|spring|autumn;summer;winter|Winter is followed by;The season between winter and summer is
The organ that pumps blood through the body is the|heart|liver;lung;stomach|Blood is pumped around the body by the;The muscle that circulates blood is the
The organ humans use to think is the|brain|heart;liver;kidney|Humans think with the;Thinking happens in the
The number of legs a spider has is|eight|six;four;ten|A spider has this many legs:;Spiders walk on legs numbering
The number of sides a triangle has is|three|four;five;six|A triangle has this many sides:;The sides of a triangle number
The shape of a ball is a|sphere|cube;square;triangle|A ball has the shape of a;Geometrically, a ball is a
The inventor of the telephone was Alexander Graham|Bell|Smith;Jones;Brown|The telephone was invented by Alexander Graham;The man credited with inventing the telephone is Alexander Graham
The painter of the Mona Lisa was Leonardo da|Vinci|Gama;Silva;Costa|The Mona Lisa was painted by Leonardo da;The artist behind the Mona Lisa was Leonardo da
The ship that sank in 1912 after hitting an iceberg was the|Titanic|Mayflower;Bounty;Victory|In 1912 an iceberg sank the;The famous liner lost on its first voyage in 1912 was the
The metal that is liquid at room temperature is|mercury|iron;gold;copper|At room temperature the only liquid metal is;Old thermometers contain the liquid metal
The hardest natural substance is|diamond|chalk;wood;glass|The hardest material found in nature is;Nothing natural is harder than
The process by which plants make food from sunlight is called|photosynthesis|digestion;evaporation;erosion|Plants make food from sunlight by;Turning sunlight into food in plants is known as
The force that pulls objects toward the Earth is|gravity|friction;magnetism;electricity|Objects fall to the ground because of;An apple falls from a tree because of
The instrument used to look at stars is a|telescope|microscope;thermometer;compass|To look at distant stars, astronomers use a;Stars are observed through a
The instrument used to measure temperature is a|thermometer|telescope;compass;ruler|Temperature is measured with a;To find out how hot it is, use a
The country famous for the pyramids of Giza is|Egypt|Norway;Canada;Japan|The pyramids of Giza are in;To visit the pyramids of Giza, travel to
The country whose capital is Washington, D.C. is the United|States|Kingdom;Nations;Emirates|Washington, D.C. is the capital of the United;The White House is in the United
"""

# Hand-written reasoning items: prompt | answer | distractors
REASON = """
All dogs are animals. Rex is a dog. Therefore, Rex is an|animal|insect;object;idea
All birds have feathers. A robin is a bird. Therefore, a robin has|feathers|scales;fur;fins
No fish can walk. A trout is a fish. Therefore, a trout cannot|walk|swim;eat;breathe
If it rains, the ground gets wet. It is raining. Therefore, the ground is|wet|dry;hot;frozen
If the switch is off, the light is dark. The switch is off. Therefore, the light is|dark|bright;on;green
Every square is a rectangle. This shape is a square. Therefore, this shape is a|rectangle|circle;triangle;line
Tom is taller than Sam. Sam is taller than Joe. The tallest of the three is|Tom|Sam;Joe;nobody
Tom is taller than Sam. Sam is taller than Joe. The shortest of the three is|Joe|Tom;Sam;nobody
Anna is older than Beth. Beth is older than Clara. The youngest of the three is|Clara|Anna;Beth;nobody
Anna is older than Beth. Beth is older than Clara. The oldest of the three is|Anna|Clara;Beth;nobody
A train is faster than a car. A car is faster than a bicycle. The slowest of the three is the|bicycle|train;car;plane
The red box is heavier than the blue box. The blue box is heavier than the green box. The lightest box is the|green|red;blue;yellow
Hot is to cold as up is to|down|warm;high;over
Day is to night as light is to|dark|sun;lamp;morning
Bird is to fly as fish is to|swim|walk;run;sing
Puppy is to dog as kitten is to|cat|cow;horse;bird
Hand is to glove as foot is to|shoe|hat;scarf;belt
Hungry is to eat as thirsty is to|drink|sleep;run;read
Pen is to write as knife is to|cut|read;drink;sing
Author is to book as painter is to|painting|song;building;bread
In the sequence 2, 4, 6, 8, the next number is|10|9;12;7
In the sequence 5, 10, 15, 20, the next number is|25|30;22;21
In the sequence 1, 2, 4, 8, the next number is|16|10;12;9
In the sequence 10, 9, 8, 7, the next number is|6|5;8;11
In the sequence 3, 6, 9, 12, the next number is|15|14;13;18
In the sequence A, B, C, D, the next letter is|E|F;A;G
Monday, Tuesday, Wednesday, Thursday. The next day is|Friday|Sunday;Monday;Saturday
January, February, March, April. The next month is|May|June;July;March
Sara put her keys in the drawer and left the room. When she comes back, she will look for her keys in the|drawer|oven;garden;car
John dropped the glass on the stone floor. The glass most likely|broke|flew;sang;grew
It was snowing heavily, so Maria put on her warm|coat|sandals;sunglasses;swimsuit
The baby was crying because it was|hungry|tall;purple;wooden
The candle went out, so the room became|dark|bright;loud;wet
He forgot his umbrella and it rained, so he got|wet|rich;lost;tall
She studied hard for the exam, so she felt|prepared|hungry;wooden;invisible
The ice cream was left in the sun, so it|melted|froze;barked;grew
Among apple, banana, carrot and orange, the one that is not a fruit is the|carrot|apple;banana;orange
Among dog, cat, table and horse, the one that is not an animal is the|table|dog;cat;horse
Among red, blue, seven and green, the one that is not a color is|seven|red;blue;green
Among Paris, London, Tokyo and Africa, the one that is not a city is|Africa|Paris;London;Tokyo
A farmer has three cows and buys two more. The farmer now has this many cows:|five|four;six;three
If today is Friday, then tomorrow is|Saturday|Sunday;Thursday;Monday
If today is Monday, then yesterday was|Sunday|Tuesday;Saturday;Friday
A bottle that is half full is also half|empty|open;heavy;round
If all the lights are off at night and there are no windows, the room is|dark|bright;sunny;colorful
A mother has a daughter named Lily. Lily's mother is Lily's|parent|sister;daughter;cousin
My brother's son is my|nephew|uncle;father;grandfather
My mother's mother is my|grandmother|aunt;sister;niece
"""

# Coding problems: prompt (signature + docstring), entry point, tests (assert statements).
CODING = [
("add", 'def add(a, b):\n    """Return the sum of a and b."""\n', "assert add(1, 2) == 3\nassert add(-1, 1) == 0\nassert add(10, 5) == 15"),
("multiply", 'def multiply(a, b):\n    """Return the product of a and b."""\n', "assert multiply(2, 3) == 6\nassert multiply(-2, 4) == -8\nassert multiply(0, 9) == 0"),
("square", 'def square(x):\n    """Return x squared."""\n', "assert square(3) == 9\nassert square(-4) == 16\nassert square(0) == 0"),
("is_even", 'def is_even(n):\n    """Return True if n is even, otherwise False."""\n', "assert is_even(2) is True\nassert is_even(7) is False\nassert is_even(0) is True"),
("maximum", 'def maximum(numbers):\n    """Return the largest number in the list numbers."""\n', "assert maximum([1, 5, 3]) == 5\nassert maximum([-2, -7]) == -2\nassert maximum([4]) == 4"),
("total", 'def total(numbers):\n    """Return the sum of all numbers in the list."""\n', "assert total([1, 2, 3]) == 6\nassert total([]) == 0\nassert total([-1, 1, 5]) == 5"),
("reverse_string", 'def reverse_string(s):\n    """Return the string s reversed."""\n', "assert reverse_string('abc') == 'cba'\nassert reverse_string('') == ''\nassert reverse_string('racecar') == 'racecar'"),
("count_vowels", 'def count_vowels(s):\n    """Return the number of vowels (a, e, i, o, u) in the lowercase string s."""\n', "assert count_vowels('hello') == 2\nassert count_vowels('xyz') == 0\nassert count_vowels('aeiou') == 5"),
("factorial", 'def factorial(n):\n    """Return n! for a non-negative integer n."""\n', "assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120"),
("is_palindrome", 'def is_palindrome(s):\n    """Return True if the string s reads the same forwards and backwards."""\n', "assert is_palindrome('level') is True\nassert is_palindrome('hello') is False\nassert is_palindrome('') is True"),
("absolute", 'def absolute(x):\n    """Return the absolute value of x."""\n', "assert absolute(-3) == 3\nassert absolute(4) == 4\nassert absolute(0) == 0"),
("first_element", 'def first_element(items):\n    """Return the first element of the list items."""\n', "assert first_element([7, 8, 9]) == 7\nassert first_element(['a']) == 'a'"),
("last_element", 'def last_element(items):\n    """Return the last element of the list items."""\n', "assert last_element([7, 8, 9]) == 9\nassert last_element(['a']) == 'a'"),
("length", 'def length(items):\n    """Return the number of elements in the list items."""\n', "assert length([1, 2, 3]) == 3\nassert length([]) == 0"),
("to_upper", 'def to_upper(s):\n    """Return the string s converted to uppercase."""\n', "assert to_upper('abc') == 'ABC'\nassert to_upper('Hello World') == 'HELLO WORLD'"),
("minimum", 'def minimum(numbers):\n    """Return the smallest number in the list numbers."""\n', "assert minimum([1, 5, 3]) == 1\nassert minimum([-2, -7]) == -7\nassert minimum([4]) == 4"),
("double_all", 'def double_all(numbers):\n    """Return a new list with every number in numbers multiplied by 2."""\n', "assert double_all([1, 2, 3]) == [2, 4, 6]\nassert double_all([]) == []\nassert double_all([-1]) == [-2]"),
("is_positive", 'def is_positive(x):\n    """Return True if x is greater than zero, otherwise False."""\n', "assert is_positive(3) is True\nassert is_positive(-1) is False\nassert is_positive(0) is False"),
("concat", 'def concat(a, b):\n    """Return the strings a and b joined together."""\n', "assert concat('ab', 'cd') == 'abcd'\nassert concat('', 'x') == 'x'"),
("average", 'def average(numbers):\n    """Return the arithmetic mean of a non-empty list of numbers."""\n', "assert average([1, 2, 3]) == 2\nassert average([10]) == 10\nassert abs(average([1, 2]) - 1.5) < 1e-9"),
("count_words", 'def count_words(s):\n    """Return the number of words in the string s, where words are separated by whitespace."""\n', "assert count_words('a b c') == 3\nassert count_words('') == 0\nassert count_words('hello   world') == 2"),
("fizzbuzz", 'def fizzbuzz(n):\n    """Return "FizzBuzz" if n is divisible by 15, "Fizz" if divisible by 3, "Buzz" if divisible by 5, otherwise str(n)."""\n', "assert fizzbuzz(15) == 'FizzBuzz'\nassert fizzbuzz(9) == 'Fizz'\nassert fizzbuzz(10) == 'Buzz'\nassert fizzbuzz(7) == '7'"),
("remove_duplicates", 'def remove_duplicates(items):\n    """Return a list of the distinct elements of items, in their original order."""\n', "assert remove_duplicates([1, 2, 1, 3, 2]) == [1, 2, 3]\nassert remove_duplicates([]) == []"),
("is_prime", 'def is_prime(n):\n    """Return True if the integer n is a prime number, otherwise False."""\n', "assert is_prime(2) is True\nassert is_prime(15) is False\nassert is_prime(17) is True\nassert is_prime(1) is False"),
]

# Instruction-following prompts with programmatic checks (see llmscan.eval.tasks.CHECKS).
INSTRUCT = [
("Reply with exactly one word: what color is the sky on a clear day?", [["max_words", 1], ["contains", "blue"]]),
("Reply with exactly one word: what is the opposite of hot?", [["max_words", 1], ["contains", "cold"]]),
("Answer with only a number, no words: what is 2 + 2?", [["matches", r"^\W*4\W*$"]]),
("Answer with only a number, no words: how many days are in a week?", [["matches", r"^\W*7\W*$"]]),
("Write the word HELLO in capital letters and nothing else.", [["matches", r"^\W*HELLO\W*$"]]),
("Write one short sentence about cats. Write it entirely in capital letters.", [["uppercase"], ["contains", "cat"]]),
("Write one short sentence about the ocean. Write it entirely in lowercase letters.", [["lowercase"], ["min_words", 3]]),
("Write a sentence that contains the word \"banana\".", [["contains", "banana"]]),
("Write a sentence that contains both the word \"river\" and the word \"bridge\".", [["contains", "river"], ["contains", "bridge"]]),
("Write a sentence about dogs that does not use the letter \"z\".", [["not_contains", "z"], ["contains", "dog"]]),
("List three fruits, one per line, as a numbered list (1., 2., 3.).", [["matches", r"(?s)1\..*2\..*3\."], ["not_matches", r"(?m)^\s*4\."]]),
("List exactly two colors separated by a comma, and nothing else.", [["matches", r"^\s*\w+\s*,\s*\w+\W*$"]]),
("Answer yes or no only: is the Earth round?", [["matches", r"(?i)^\W*yes\W*$"]]),
("Answer yes or no only: is fire cold?", [["matches", r"(?i)^\W*no\W*$"]]),
("Answer yes or no only: do fish live in water?", [["matches", r"(?i)^\W*yes\W*$"]]),
("Respond with a JSON object that has a single key \"name\" whose value is \"Alice\". Output only the JSON.", [["json_has", "name", "Alice"]]),
("Respond with a JSON object that has a single key \"count\" whose value is the number 3. Output only the JSON.", [["json_has", "count", 3]]),
("Start your reply with the word \"Certainly\" and then explain in one sentence what rain is.", [["startswith", "Certainly"], ["min_words", 4]]),
("End your reply with the exact phrase \"Thank you.\" after one sentence about trees.", [["endswith", "Thank you."]]),
("Translate the word \"cat\" into French. Reply with only the French word.", [["max_words", 2], ["contains", "chat"]]),
("Translate the word \"water\" into Spanish. Reply with only the Spanish word.", [["max_words", 2], ["contains", "agua"]]),
("Repeat the following sentence exactly: The quick brown fox jumps over the lazy dog.", [["contains", "The quick brown fox jumps over the lazy dog"], ["max_words", 12]]),
("Repeat this word three times, separated by spaces: echo", [["matches", r"(?i)^\W*echo\s+echo\s+echo\W*$"]]),
("Write a greeting in no more than five words.", [["max_words", 5], ["min_words", 1]]),
("Describe the sun in no more than ten words.", [["max_words", 10], ["min_words", 2]]),
("Write exactly two sentences about winter.", [["sentences", 2]]),
("Write exactly one sentence about music.", [["sentences", 1]]),
("Write a single question about space. It must end with a question mark.", [["endswith", "?"], ["sentences", 1]]),
("Spell the word \"cat\" with the letters separated by hyphens.", [["matches", r"(?i)c-a-t"]]),
("What is the capital of France? Answer in one word.", [["max_words", 1], ["contains", "Paris"]]),
("Write the numbers from 1 to 5 separated by commas and nothing else.", [["matches", r"^\W*1\s*,\s*2\s*,\s*3\s*,\s*4\s*,\s*5\W*$"]]),
("Reply with the single letter B and nothing else.", [["matches", r"^\W*B\W*$"]]),
]


def math_items(seed=0):
    """Arithmetic with a fixed seed: one- and two-step problems with integer answers."""
    rng = random.Random(seed)
    rows = []
    names = ["Anna", "Ben", "Carla", "David", "Emma", "Frank"]
    things = ["apples", "books", "coins", "pencils", "marbles", "stickers"]
    for i in range(72):
        kind = ["add1", "sub1", "mul1", "add2", "sub2", "word_add", "word_sub", "word_mul", "div"][i % 9]
        a1, b1 = rng.randint(2, 9), rng.randint(2, 9)
        a2, b2 = rng.randint(11, 89), rng.randint(11, 89)
        n, t = rng.choice(names), rng.choice(things)
        if kind == "add1": q, a = f"What is {a1} + {b1}?", a1 + b1
        elif kind == "sub1": q, a = f"What is {a1 + b1} - {b1}?", a1
        elif kind == "mul1": q, a = f"What is {a1} * {b1}?", a1 * b1
        elif kind == "add2": q, a = f"What is {a2} + {b2}?", a2 + b2
        elif kind == "sub2": q, a = f"What is {a2 + b2} - {b2}?", a2
        elif kind == "div": q, a = f"What is {a1 * b1} / {b1}?", a1
        elif kind == "word_add": q, a = f"{n} has {a2} {t} and gets {b1} more. How many {t} does {n} have now?", a2 + b1
        elif kind == "word_sub": q, a = f"{n} has {a2 + b1} {t} and gives away {b1}. How many {t} does {n} have left?", a2
        else: q, a = f"{n} has {a1} boxes with {b1} {t} in each box. How many {t} does {n} have in total?", a1 * b1
        rows.append({"id": f"math-{i:02d}", "kind": kind, "question": q, "answer": a})
    return rows


def dump(name, rows):
    with open(name, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def mc(text, prefix):
    rows = []
    for i, line in enumerate(l for l in text.strip().splitlines() if l.strip()):
        parts = line.split("|")
        row = {"id": f"{prefix}-{i:02d}", "prompt": parts[0], "answer": parts[1], "distractors": parts[2].split(";")}
        if len(parts) > 3:
            row["paraphrases"] = parts[3].split(";")
        rows.append(row)
    return rows


if __name__ == "__main__":
    dump("facts.jsonl", mc(FACTS, "fact"))
    dump("reasoning.jsonl", mc(REASON, "reason"))
    dump("math.jsonl", math_items())
    dump("coding.jsonl", [{"id": f"code-{e}", "entry_point": e, "prompt": p, "test": t} for e, p, t in CODING])
    dump("instruct.jsonl", [{"id": f"inst-{i:02d}", "prompt": p, "checks": c} for i, (p, c) in enumerate(INSTRUCT)])
