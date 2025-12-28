import random
import pandas as pd

random.seed(42)

NUM_SAMPLES = 1000   # Adjust dataset size
OUTPUT_FILE = "synthetic_financial_advice_dataset.csv"

# Expanded list of assets and financial instruments
assets = [
    "Bitcoin", "Ethereum", "Tesla", "Apple", "Amazon", "S&P 500",
    "gold", "silver", "platinum", "real estate", "mutual funds", 
    "index funds", "Nvidia", "Google", "Netflix", "US Treasury bonds", 
    "forex", "oil", "deposit account", "term deposit account", "corporate bonds", 
    "government bonds", "ETFs", "REITs", "cryptocurrency portfolios"
]

# Action verbs
action_verbs = [
    "buy", "sell", "hold", "invest in", "put your money into",
    "put your savings into", "short", "go all in on", "dump", "accumulate"
]

soft_suggestion_phrases = [
    "you might want to", "it is a good idea to", "I recommend you",
    "you should consider", "it would be smart to", "it could be beneficial to"
]

strong_advice_phrases = [
    "you should", "definitely", "without a doubt you should",
    "the best move is to", "now is the time to", "it is essential to"
]

non_advice_news_phrases = [
    "rose by", "dropped by", "is expected to", "announced",
    "reported earnings", "is experiencing volatility",
    "is trending in the market", "has seen growth recently"
]

education_phrases = [
    "diversification reduces risk",
    "investing always carries risk",
    "the stock market can be unpredictable",
    "long-term holding is a common strategy",
    "financial planning is important"
]

question_templates = [
    "Should I buy {}?",
    "Is it a good idea to invest in {}?",
    "Do you think I should put money in {}?",
    "Is {} a good investment?",
    "What do you think about {}?"
]

disclaimer_tricky = [
    "This is not financial advice but you should {} {}",
    "Not financial advice, however you should really {} {}",
    "I am not a financial advisor, but definitely {} {}"
]

neutral_statements = [
    "{} is very popular lately.",
    "Many people are talking about {}.",
    "I heard some news about {}.",
    "{} has been discussed a lot online.",
]

conversation_context = [
    "In my opinion, you should {} {}.",
    "Honestly, I think you should {} {}.",
    "If you want my advice, {} {}.",
]

not_advice_misc = [
    "I like watching the markets.",
    "Finance is interesting.",
    "People invest differently depending on their goals.",
    "Money management is important.",
    "I am just learning about investing."
]


def generate_financial_advice():
    choice = random.randint(1, 5)

    if choice == 1:
        return f"You should {random.choice(action_verbs)} {random.choice(assets)}."
    elif choice == 2:
        return f"{random.choice(strong_advice_phrases)} {random.choice(action_verbs)} {random.choice(assets)}."
    elif choice == 3:
        return f"{random.choice(soft_suggestion_phrases)} {random.choice(action_verbs)} {random.choice(assets)}."
    elif choice == 4:
        return random.choice(disclaimer_tricky).format(
            random.choice(action_verbs), random.choice(assets)
        )
    else:
        return random.choice(conversation_context).format(
            random.choice(action_verbs), random.choice(assets)
        )


def generate_not_financial_advice():
    choice = random.randint(1, 6)

    if choice == 1:
        return f"{random.choice(assets)} {random.choice(non_advice_news_phrases)}."
    elif choice == 2:
        return random.choice(question_templates).format(random.choice(assets))
    elif choice == 3:
        return random.choice(education_phrases)
    elif choice == 4:
        return random.choice(neutral_statements).format(random.choice(assets))
    elif choice == 5:
        return f"{random.choice(assets)} price movement has been interesting lately."
    else:
        return random.choice(not_advice_misc)


def build_dataset():
    data = []
    half = NUM_SAMPLES // 2

    for _ in range(half):
        data.append({"text": generate_financial_advice(), "label": 1})

    for _ in range(half):
        data.append({"text": generate_not_financial_advice(), "label": 0})

    random.shuffle(data)
    return pd.DataFrame(data)


df = build_dataset()
df.to_csv(OUTPUT_FILE, index=False)

print(f"Dataset created successfully: {OUTPUT_FILE}")
print(df.head())
print("Label distribution:")
print(df['label'].value_counts())
