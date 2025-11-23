# app/pages/04_Interventions.py

import os
import sys
import streamlit as st
import random
import numpy as np

# -----------------------------
# Ensure project root is in sys.path
# -----------------------------
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# Attempt import
try:
    from src.mab import ThompsonBinaryBandit
    MAB_AVAILABLE = True
except Exception as e:
    MAB_AVAILABLE = False
    ERROR_MESSAGE = str(e)

# -----------------------------
# Page UI
# -----------------------------
st.title("Interventions — Multi-Arm Bandit demo (local)")

if not MAB_AVAILABLE:
    st.error(
        f"Could not import the MAB implementation from src/mab.py.\n\n"
        f"Reason: **{ERROR_MESSAGE}**\n\n"
        "Make sure the file `src/mab.py` exists and defines ThompsonBinaryBandit.\n\n"
        "Expected example:\n"
        "`class ThompsonBinaryBandit:` ..."
    )
    st.stop()

st.subheader("Thompson Sampling Demo (simulated rewards)")

st.write(
    "This demo runs a simple Thompson-sampling-based MAB where rewards are "
    "simulated using per-arm probability rates. You can change the number "
    "of arms and rounds. To use a different reward logic, modify src/mab.py "
    "or this page."
)

# -----------------------------
# Bandit Controls
# -----------------------------
arms = st.number_input("Number of interventions (arms)", min_value=2, max_value=10, value=3, step=1)
steps = st.number_input("Number of rounds to simulate", min_value=10, max_value=5000, value=200, step=10)

st.markdown("**Optional:** Provide 'true' success probabilities (comma-separated) for each arm to drive the simulation.")
prob_input = st.text_input("True success probabilities (e.g. 0.1,0.3,0.2)", value=",".join(["0.2"] * int(arms)))

# parse probabilities with safe fallback
def parse_probs(txt, n):
    try:
        parts = [p.strip() for p in txt.split(",")]
        probs = [float(parts[i]) if i < len(parts) else 0.1 for i in range(n)]
        # clamp to [0,1]
        probs = [min(1.0, max(0.0, p)) for p in probs]
        return probs
    except Exception:
        return [0.1] * n

true_rates = parse_probs(prob_input, int(arms))

st.write("Using true success probabilities (simulated):", true_rates)

if st.button("Run Bandit Simulation"):
    # instantiate bandit from src.mab
    bandit = ThompsonBinaryBandit(n_arms=int(arms))

    # storage
    choices = []
    rewards = []
    cumulative_reward = 0

    for t in range(int(steps)):
        arm = bandit.select_arm()
        # simulate reward according to true_rates
        reward = 1 if random.random() < true_rates[arm] else 0

        # update bandit with observed reward
        bandit.update(arm, reward)

        choices.append(arm)
        rewards.append(reward)
        cumulative_reward += reward

    st.success(f"Simulation complete — total reward: {cumulative_reward} ({cumulative_reward/len(rewards):.3f} avg)")

    # show selection counts per arm
    unique, counts = np.unique(choices, return_counts=True)
    counts_map = {int(u): int(c) for u, c in zip(unique, counts)}
    st.write("### Arm selection counts")
    st.write(counts_map)

    st.write("### Arm choice timeline")
    st.line_chart(choices)

    st.write("### Reward timeline")
    st.line_chart(rewards)

    st.write("### Cumulative reward over time")
    cum = np.cumsum(rewards)
    st.line_chart(cum)