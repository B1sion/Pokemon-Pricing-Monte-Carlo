import json
import uuid
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math

# Load Excel file
deck1 = pd.read_excel(
    r'C:\Users\thetr\Desktop\Work\Chins pokemon thing\Stats pokemon thing.xlsx',
    sheet_name='Card bank'
)

# Global Variables
N = 500
game_runs = 1000
rng = np.random.default_rng(1)  # global seed
no_of_types = deck1["Type"].nunique()
type_beats = {"Water": "Fire", "Fire": "Grass", "Grass": "Water"}  # key beats value
type_index = {"Water": 0, "Fire": 1, "Grass": 2, "Psychic": 3}  # standardized as indices
per_play = 1
payout = 2
Max_retries = 10

def weighted_median_hp(df):
    s = df.sort_values('HP')
    c = s['Qty'].cumsum()
    cutoff = s['Qty'].sum() / 2
    return s.loc[c >= cutoff, 'HP'].iloc[0]

median_hp = weighted_median_hp(deck1)

# ---------- Guessers ----------
def smart_guesser(card_indexs, med_hp, relv_stats):
    card_hp = relv_stats[0][0]
    if card_hp < med_hp:
        guess_1 = 1
    elif card_hp > med_hp:
        guess_1 = 0
    else:
        guess_1 = rng.integers(0, 2)

    # Use type indices
    types = list(type_index.values())
    for t in [relv_stats[0][1], relv_stats[1][1]]:
        if t in types:
            types.remove(t)

    guess_2 = types[rng.integers(0, len(types))]
    return (guess_1, guess_2)

def random_guesser():
    guess_1 = rng.integers(0, 2)
    guess_2 = rng.integers(0, len(type_index))
    return (guess_1, guess_2)


# ---------- Add Card ----------
def add_card(Deck, name, hp, type_, qty, is_ex=False, cost=payout):
    if hp < 0 or qty < 0 or cost < 0:
        raise Exception(f"Invalid amount of hp/qty/cost")
    Deck.loc[len(Deck)] = [name, hp, type_, is_ex, qty, cost]


# ---------- Game Logic ----------
def game_round(deck, random_guess, cost=payout, m_retries=Max_retries):
    # Draw 3 distinct cards
    card_indexs = rng.choice(deck.index.to_numpy(), size=3, replace=False)
    relevant_stats = [
        (deck.loc[card_indexs[0], "HP"], type_index[deck.loc[card_indexs[0], "Type"]]),
        (deck.loc[card_indexs[1], "HP"], type_index[deck.loc[card_indexs[1], "Type"]]),
        type_index[deck.loc[card_indexs[2], "Type"]]
    ]

    if random_guess:
        guesser = random_guesser()
    else:
        guesser = smart_guesser(card_indexs, median_hp, relevant_stats)

    r1 = round_1(relevant_stats, guesser[0], card_indexs, cost, deck, m_retries, random_guess)
    if r1[0] == 0:  # Stage 1 lost
        r1 = [r1[0], r1[1] + (None,)]
        return r1

    r2 = round_2(relevant_stats, guesser[1], card_indexs)

    if r2[0] == 0:  # Stage 2 lost
        r1[0] = 0

    r1[1] = r1[1] + (r2[1],)
    return r1


def round_1(relv_stats, guess, card_indexs, cost, deck, retries,r_guess):
    hp0, t0 = relv_stats[0]
    hp1, t1 = relv_stats[1]

    loss_case = [0, (int(card_indexs[0]), int(card_indexs[1]))]
    won_case = [1, (int(card_indexs[0]), int(card_indexs[1]))]

    # wrong HP guess -> loss
    if (hp0 < hp1 and guess == 0) or (hp0 > hp1 and guess == 1):
        return loss_case

    # tie -> resolve by type
    if hp0 == hp1:
        type0_str = list(type_index.keys())[t0]
        type1_str = list(type_index.keys())[t1]
        if type_beats.get(type0_str) == type1_str:
            return won_case
        elif type_beats.get(type1_str) == type0_str:
            return loss_case
        else:
            # Same type or Psychic -> retry safely
            if retries > 0:
                return game_round(deck, random_guess=r_guess, m_retries=retries - 1 )
            else:
                return loss_case  # fail safe

    # correct HP guess -> continue
    return won_case


def round_2(relv_stats, guess, card_indexs):
    t2 = relv_stats[2]
    is_correct = (t2 == int(guess))
    return (1 if is_correct else 0, int(card_indexs[2]))


# ---------- Simulation ----------
def simulate_session(deck, random_guess=True, G=game_runs, reward=payout, cost=per_play):
    path = []
    deck_copy = deck.copy()
    num_cards = len(deck)
    pnl_path = []
    pnl = 0

    for col in ["Card 1 wins","Card 2 wins","Card 1 losses","Card 2 losses"]:
        deck_copy[col] = 0

    r1_loss = wins = losses = 0

    for i in range(G):
        outcome = game_round(deck, random_guess)
        pnl += cost
        if outcome[0] == 0:
            losses += 1
            # stage-1 loss iff stage-2 index is None
            if outcome[1][2] is None:
                r1_loss += 1
                deck_copy.loc[outcome[1][0], 'Card 1 losses'] += 1
                deck_copy.loc[outcome[1][1], 'Card 2 losses'] += 1
        else:
            wins += 1
            deck_copy.loc[outcome[1][0], 'Card 1 wins'] += 1
            deck_copy.loc[outcome[1][1], 'Card 2 wins'] += 1
            pnl -= reward  

        pnl_path.append(pnl)
        path.append(outcome)

    stats = (r1_loss, losses, wins)
    return (stats, deck_copy, path, pnl_path)


# ---------- Monte Carlo ----------
def monte_hall(deck,random_guess = True, G=game_runs, reward=payout, cost=per_play, repeats=N):
    path_collection = []
    for i in range(repeats + 1):
        session = simulate_session(deck,random_guess, G, reward, cost)
        path_collection.append(session[3])
        #print(f"Running {i} iteration")
    print("Done")
    return path_collection


# ---------- Compute expected P&L and variance ----------
def pnl_statistics(simul):
    final_pnls = np.array([path[-1] for path in simul])
    
    # Calculate expected PNL
    expected_pnl = np.mean(final_pnls)
    
    # Calculate variance
    variance = np.var(final_pnls)
    
    # Calculate standard deviation
    sd = math.sqrt(variance)
    
    # Calculate 5th percentile
    p5 = np.percentile(final_pnls, 5)

    p25 = np.percentile(final_pnls, 25)
    
    # Calculate SD as a percentage of expected PNL
    sd_percentage = 100 * (sd / expected_pnl) if expected_pnl != 0 else 0
    
    print(f"Expected PNL: {expected_pnl}")
    print(f"Variance: {variance}")
    print(f"Standard Deviation: {sd}")
    print(f"5th Percentile PNL: {p5}")
    print(f"Standard Deviation as % of PNL: {sd_percentage}%")
    
    return (p5, p25, expected_pnl, sd, sd_percentage)



# ----------- Stats analysis ------------------------
def pnl_statistics_analysis(deck, r_guesser, min_multiple, max_multiple, steps=1):
    stats = list()
    for i in np.arange(min_multiple, max_multiple, steps):
        print(f"Running {i} iteration")
        simul_data = monte_hall(deck, random_guess=r_guesser, reward=1 + i, cost=1)
        x = pnl_statistics(simul_data)
        stats.append((i + 1,) + x )  # Add percentiles to the stats
        print(stats)
    return stats