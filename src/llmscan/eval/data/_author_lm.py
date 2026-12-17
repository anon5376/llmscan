"""Source of the hand-written bundled texts. Run `python _author_lm.py` to rewrite the JSONL files."""
import json

EN = """
The river had been rising since Tuesday, and by Friday the lower fields were under water. Farmers moved their cattle to the hill pastures and stacked sandbags along the road. Nobody in the village could remember a flood like it, although the oldest residents said their grandparents had described one that carried away the mill.
||
A transistor is a semiconductor device that can amplify or switch electrical signals. Modern processors contain billions of them, each only a few nanometers wide. When a small voltage is applied to the gate, current flows between the source and the drain, which lets the transistor act as a switch that is either on or off.
||
Bread needs only four ingredients: flour, water, salt and yeast. Mix them until a rough dough forms, then knead it for ten minutes until it becomes smooth and elastic. Leave the dough in a warm place until it has doubled in size, shape it into a loaf, and bake it in a hot oven until the crust is deep brown.
||
The committee met on Monday to discuss the budget for the coming year. Several members argued that spending on road repairs should be increased, while others wanted more money for the public library. After two hours of debate, they agreed to postpone the decision until the treasurer could provide more detailed figures.
||
Photosynthesis is the process by which plants convert light into chemical energy. Chlorophyll in the leaves absorbs sunlight, and the plant uses that energy to combine carbon dioxide from the air with water from the soil. The result is glucose, which the plant uses for growth, and oxygen, which is released into the atmosphere.
||
She opened the letter slowly, afraid of what it might say. The handwriting was her brother's, small and careful, just as it had been when they were children. He wrote that he was well, that the winter had been hard, and that he hoped to come home in the spring if the roads were clear.
||
In a binary search, the algorithm repeatedly divides a sorted list in half. It compares the middle element with the target value. If they are equal, the search is finished. If the target is smaller, the search continues in the left half; otherwise it continues in the right half. This takes logarithmic time.
||
The train to the coast leaves at seven in the morning and arrives shortly before noon. Tickets can be bought at the station or online, and children under five travel free. During the summer months the carriages are crowded, so passengers are advised to reserve a seat at least a week in advance.
||
Honeybees communicate the location of food with a movement known as the waggle dance. A returning forager walks in a straight line while shaking her body, then circles back and repeats the run. The angle of the line shows the direction of the flowers relative to the sun, and its length shows the distance.
||
The old bookshop on the corner closed last month after sixty years in business. Its owner said that fewer people came in each year, and that the rent had doubled since the new shopping center opened. Regular customers organized a small party on the last day and bought nearly every book that remained on the shelves.
||
Water boils at a lower temperature at high altitude because the air pressure is lower. On a tall mountain, a pot of water may boil at only eighty-five degrees Celsius. Food therefore takes longer to cook, and climbers often carry pressure cookers, which raise the boiling point by trapping steam inside a sealed pot.
||
When the meeting ended, Daniel stayed behind to collect his notes. He had expected the proposal to be rejected, so the manager's approval surprised him. Now he had three months to build a working prototype, a small team to help him, and no clear idea of where to begin.
||
The Roman Empire reached its greatest extent in the second century, stretching from Britain in the north to Egypt in the south. Roads connected distant provinces to the capital, and a common legal system applied across the territory. Trade flourished, and cities far from Rome built theaters, baths and aqueducts in the Roman style.
||
To change a flat tire, first park the car on level ground and apply the hand brake. Loosen the wheel nuts slightly before raising the car with the jack. Remove the nuts and the damaged wheel, fit the spare, and tighten the nuts by hand. Lower the car and then tighten the nuts fully.
||
Economists use the term inflation to describe a general rise in prices over time. When inflation is high, each unit of currency buys fewer goods and services than before. Central banks usually try to keep inflation low and stable by adjusting interest rates, which influence how much people and companies borrow and spend.
||
The children spent the whole afternoon building a fort from blankets and chairs. When it was finished, they carried in a flashlight, a plate of biscuits and all of their favorite books. Their mother found them asleep inside an hour later, with the flashlight still shining on an open page.
||
A vaccine trains the immune system to recognize a particular pathogen without causing the disease itself. It usually contains a weakened or inactive form of the microbe, or a fragment of it. After vaccination, the body produces antibodies and memory cells, so that it can respond quickly if it meets the real pathogen later.
||
The museum will be closed for renovation from January until the end of March. During this period the main collection will be moved to a temporary gallery in the town hall. Visitors who have already purchased annual passes will receive an extension of three months, and school visits will continue as planned.
||
Every morning the fisherman checked the sky before he untied his boat. A red sunrise meant wind later in the day, and gulls staying close to the shore meant a storm was near. He had learned these signs from his father, and in forty years at sea they had rarely been wrong.
||
In object-oriented programming, a class defines the data and behavior shared by a group of objects. Each object created from the class is called an instance. Inheritance allows a new class to reuse the methods of an existing one, and polymorphism lets different classes respond to the same method call in their own way.
||
The desert looks empty during the day, but it comes alive at night. Small rodents leave their burrows to search for seeds, and owls and foxes hunt them in the dark. Many desert plants open their flowers only after sunset, when the air is cool and moths arrive to pollinate them.
||
After the storm, the power was out for three days. We cooked on a camping stove, read by candlelight and went to bed early. The neighbors shared what they had in their freezers before it spoiled, and on the second evening the whole street ate dinner together in the garden behind our house.
||
Plate tectonics explains how the outer shell of the Earth is divided into large plates that move slowly over the mantle. Where two plates collide, mountains rise or one plate slides beneath the other. Where they separate, molten rock wells up to form new crust. Most earthquakes and volcanoes occur along these boundaries.
||
The company announced on Thursday that its profits had fallen by twelve percent in the last quarter. Executives blamed higher shipping costs and weak demand in Europe. Shares dropped sharply when the market opened, although analysts noted that sales of the firm's newest product had been stronger than expected.
||
Learning a musical instrument takes patience. At first, even a simple melody feels impossible, and the fingers refuse to move where they should. But with a little practice every day, the movements become automatic. After a few months, most students are surprised to find that they can play songs they once thought were far too difficult.
||
The human heart beats about one hundred thousand times a day. With each beat, it pumps blood through a network of arteries, veins and capillaries that reaches every part of the body. The blood carries oxygen and nutrients to the cells and removes carbon dioxide and other waste products.
||
Dear Mr. Hughes, thank you for your application for the position of assistant editor. We were impressed by your experience and would like to invite you to an interview next Wednesday at ten o'clock. Please bring copies of your recent work and let us know if this time is not convenient.
||
Snow began to fall as they reached the top of the pass. The guide told them to stay close together and to follow the line of wooden poles that marked the trail. Below them, the valley had already disappeared into the cloud, and the only sound was the wind moving through the rocks.
||
A prime number is a whole number greater than one that cannot be divided evenly by any number except one and itself. The first few primes are two, three, five, seven and eleven. There are infinitely many primes, a fact that was proved by the Greek mathematician Euclid more than two thousand years ago.
||
The city council has approved plans for a new park beside the canal. The design includes a playground, a small lake and more than two hundred trees. Construction is expected to begin next spring and to last about eighteen months. Local residents were consulted, and most of them supported the project.
"""

CODE = [
("python", '''def fibonacci(n):
    """Return the first n Fibonacci numbers."""
    result = []
    a, b = 0, 1
    for _ in range(n):
        result.append(a)
        a, b = b, a + b
    return result


if __name__ == "__main__":
    print(fibonacci(10))
'''),
("python", '''import json


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)
    if "name" not in config:
        raise ValueError("config is missing a name")
    return config


class Counter:
    def __init__(self):
        self.counts = {}

    def add(self, key):
        self.counts[key] = self.counts.get(key, 0) + 1

    def most_common(self):
        return sorted(self.counts.items(), key=lambda item: item[1], reverse=True)
'''),
("python", '''def binary_search(items, target):
    low, high = 0, len(items) - 1
    while low <= high:
        mid = (low + high) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
'''),
("javascript", '''function debounce(fn, delay) {
  let timer = null;
  return function (...args) {
    clearTimeout(timer);
    timer = setTimeout(() => fn.apply(this, args), delay);
  };
}

const button = document.querySelector("#save");
button.addEventListener("click", debounce(() => {
  console.log("saved");
}, 300));
'''),
("javascript", '''async function fetchUser(id) {
  const response = await fetch(`/api/users/${id}`);
  if (!response.ok) {
    throw new Error(`Request failed with status ${response.status}`);
  }
  const user = await response.json();
  return { id: user.id, name: user.name };
}
'''),
("c", '''#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <count>\\n", argv[0]);
        return 1;
    }
    int n = atoi(argv[1]);
    long sum = 0;
    for (int i = 1; i <= n; i++) {
        sum += i;
    }
    printf("%ld\\n", sum);
    return 0;
}
'''),
("sql", '''SELECT c.name, COUNT(o.id) AS order_count, SUM(o.total) AS revenue
FROM customers AS c
JOIN orders AS o ON o.customer_id = c.id
WHERE o.created_at >= '2024-01-01'
GROUP BY c.name
HAVING COUNT(o.id) > 5
ORDER BY revenue DESC
LIMIT 10;
'''),
("bash", '''#!/bin/bash
set -euo pipefail

for file in *.log; do
    if [ -f "$file" ]; then
        lines=$(wc -l < "$file")
        echo "$file has $lines lines"
        gzip "$file"
    fi
done
'''),
("java", '''public class Stack<T> {
    private final java.util.ArrayList<T> items = new java.util.ArrayList<>();

    public void push(T item) {
        items.add(item);
    }

    public T pop() {
        if (items.isEmpty()) {
            throw new RuntimeException("stack is empty");
        }
        return items.remove(items.size() - 1);
    }

    public boolean isEmpty() {
        return items.isEmpty();
    }
}
'''),
("rust", '''fn main() {
    let numbers = vec![3, 1, 4, 1, 5, 9, 2, 6];
    let mut largest = numbers[0];
    for &n in numbers.iter() {
        if n > largest {
            largest = n;
        }
    }
    let total: i32 = numbers.iter().sum();
    println!("largest = {}, total = {}", largest, total);
}
'''),
("html", '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Contact</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <form action="/contact" method="post">
    <label for="email">Email</label>
    <input type="email" id="email" name="email" required>
    <button type="submit">Send</button>
  </form>
</body>
</html>
'''),
("python", '''import unittest


class TestMath(unittest.TestCase):
    def test_addition(self):
        self.assertEqual(1 + 1, 2)

    def test_division_by_zero(self):
        with self.assertRaises(ZeroDivisionError):
            1 / 0


if __name__ == "__main__":
    unittest.main()
'''),
]

# The same six sentences in eleven languages (translated by the authors of this file).
ML = {
"en": ["The sun rises in the east and sets in the west.", "My sister works as a doctor in a large hospital.", "We bought bread, cheese and apples at the market this morning.", "The children are playing in the garden because the weather is good.", "Water freezes at zero degrees and boils at one hundred degrees.", "I would like a cup of coffee with milk, please."],
"es": ["El sol sale por el este y se pone por el oeste.", "Mi hermana trabaja como médica en un hospital grande.", "Esta mañana compramos pan, queso y manzanas en el mercado.", "Los niños están jugando en el jardín porque hace buen tiempo.", "El agua se congela a cero grados y hierve a cien grados.", "Quisiera una taza de café con leche, por favor."],
"fr": ["Le soleil se lève à l'est et se couche à l'ouest.", "Ma sœur travaille comme médecin dans un grand hôpital.", "Ce matin, nous avons acheté du pain, du fromage et des pommes au marché.", "Les enfants jouent dans le jardin parce qu'il fait beau.", "L'eau gèle à zéro degré et bout à cent degrés.", "Je voudrais une tasse de café au lait, s'il vous plaît."],
"de": ["Die Sonne geht im Osten auf und im Westen unter.", "Meine Schwester arbeitet als Ärztin in einem großen Krankenhaus.", "Heute Morgen haben wir auf dem Markt Brot, Käse und Äpfel gekauft.", "Die Kinder spielen im Garten, weil das Wetter schön ist.", "Wasser gefriert bei null Grad und kocht bei hundert Grad.", "Ich hätte gern eine Tasse Kaffee mit Milch, bitte."],
"it": ["Il sole sorge a est e tramonta a ovest.", "Mia sorella lavora come medico in un grande ospedale.", "Stamattina abbiamo comprato pane, formaggio e mele al mercato.", "I bambini giocano in giardino perché il tempo è bello.", "L'acqua gela a zero gradi e bolle a cento gradi.", "Vorrei una tazza di caffè con latte, per favore."],
"pt": ["O sol nasce no leste e se põe no oeste.", "Minha irmã trabalha como médica em um hospital grande.", "Hoje de manhã compramos pão, queijo e maçãs no mercado.", "As crianças estão brincando no jardim porque o tempo está bom.", "A água congela a zero graus e ferve a cem graus.", "Eu gostaria de uma xícara de café com leite, por favor."],
"ru": ["Солнце встаёт на востоке и садится на западе.", "Моя сестра работает врачом в большой больнице.", "Сегодня утром мы купили на рынке хлеб, сыр и яблоки.", "Дети играют в саду, потому что погода хорошая.", "Вода замерзает при нуле градусов и кипит при ста градусах.", "Я бы хотел чашку кофе с молоком, пожалуйста."],
"zh": ["太阳从东方升起，在西方落下。", "我姐姐在一家大医院当医生。", "今天早上我们在市场买了面包、奶酪和苹果。", "孩子们在花园里玩，因为天气很好。", "水在零度结冰，在一百度沸腾。", "请给我一杯加牛奶的咖啡。"],
"ja": ["太陽は東から昇り、西に沈みます。", "私の姉は大きな病院で医者として働いています。", "今朝、私たちは市場でパンとチーズとりんごを買いました。", "天気がいいので、子供たちは庭で遊んでいます。", "水は零度で凍り、百度で沸騰します。", "ミルク入りのコーヒーを一杯お願いします。"],
"ar": ["تشرق الشمس من الشرق وتغرب في الغرب.", "تعمل أختي طبيبة في مستشفى كبير.", "اشترينا هذا الصباح خبزاً وجبناً وتفاحاً من السوق.", "الأطفال يلعبون في الحديقة لأن الطقس جميل.", "يتجمد الماء عند صفر درجة ويغلي عند مئة درجة.", "أريد فنجان قهوة بالحليب من فضلك."],
"hi": ["सूरज पूर्व में उगता है और पश्चिम में डूबता है।", "मेरी बहन एक बड़े अस्पताल में डॉक्टर के रूप में काम करती है।", "आज सुबह हमने बाज़ार से रोटी, पनीर और सेब खरीदे।", "बच्चे बगीचे में खेल रहे हैं क्योंकि मौसम अच्छा है।", "पानी शून्य डिग्री पर जमता है और सौ डिग्री पर उबलता है।", "कृपया मुझे दूध वाली एक कप कॉफ़ी चाहिए।"],
}

# word -> translations, for cloze items "The <language> word for "<word>" is"
WORDS = {
 "Spanish": {"water": "agua", "house": "casa", "dog": "perro", "book": "libro", "night": "noche", "friend": "amigo"},
 "French": {"water": "eau", "house": "maison", "dog": "chien", "book": "livre", "night": "nuit", "friend": "ami"},
 "German": {"water": "Wasser", "house": "Haus", "dog": "Hund", "book": "Buch", "night": "Nacht", "friend": "Freund"},
 "Italian": {"water": "acqua", "house": "casa", "dog": "cane", "book": "libro", "night": "notte", "friend": "amico"},
 "Portuguese": {"water": "água", "house": "casa", "dog": "cachorro", "book": "livro", "night": "noite", "friend": "amigo"},
 "Russian": {"water": "вода", "house": "дом", "dog": "собака", "book": "книга", "night": "ночь", "friend": "друг"},
}

PROMPTS = [
 "Once upon a time, in a small village by the sea,", "The most important thing to remember when learning to cook is",
 "Scientists have recently discovered that", "My favorite memory from childhood is the day when",
 "The history of the bicycle begins in", "In order to stay healthy, people should",
 "The old lighthouse keeper looked out at the storm and", "There are three main reasons why cities grow:",
 "Yesterday I went to the library because", "The difference between weather and climate is that",
 "When the spaceship landed on the red planet, the crew", "A good teacher is someone who",
 "The recipe for a simple vegetable soup is as follows:", "During the long winter, the animals in the forest",
 "The invention of the printing press changed the world because", "If you want to learn a new language, the best approach is",
 "The detective opened the door and immediately noticed", "Trees are important for the environment because",
 "On the first day of school, the new student", "The ocean covers most of the planet, and",
 "Computers work by", "In the middle of the desert, the travelers found",
 "The best way to save money is", "Long ago, people believed that the stars were",
]

def dump(name, rows):
    with open(name, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    dump("lm_en.jsonl", [{"id": f"en-{i:02d}", "text": " ".join(t.split())} for i, t in enumerate(EN.strip().split("||"))])
    dump("code_lm.jsonl", [{"id": f"code-{i:02d}", "lang": l, "text": t} for i, (l, t) in enumerate(CODE)])
    dump("multilingual_lm.jsonl", [{"id": f"{l}-{i}", "lang": l, "text": s} for l, ss in ML.items() for i, s in enumerate(ss)])
    rows = []
    for lang, words in WORDS.items():
        for w, t in words.items():
            others = [v for k, v in words.items() if v != t]
            wi = list(words).index(w)
            rows.append({"id": f"{lang[:2].lower()}-{w}", "lang": lang, "prompt": f'The {lang} word for "{w}" is "', "sep": "",
                         "answer": t, "distractors": [others[(wi + j) % len(others)] for j in range(3)]})
    dump("multilingual_mc.jsonl", rows)
    dump("gen_prompts.jsonl", [{"id": f"gen-{i:02d}", "prompt": p} for i, p in enumerate(PROMPTS)])
