# Ask, Verify, Teach: Deep RL

* **Pair number:2**
* **Partner 1:Neil Anthony Balbutin,** (name, student ID, AI tool)
* **Partner 2:Vandyke M. Daminar, 2023-0360, Google Ai Studio** (name, student ID, AI tool)
* **Partner 3 (group of 3 only):**

## Warm-up (each partner, before comparing)

**Partner 1:**
* **W1:** The reinforced learning agent gets its own answers
* **W2:** 0.67
* **W3:** I would rather walk through a cliff

**Partner 2:**
* **W1:** the reinforcement learning agent gets feedback based on its answer.
* **W2:** 0.5
* **W3:** walk next to the cliff if it means it is the shortest path since the chance of slipping is only 10%

## Station A (Partner 1)
* **Explore:** A1 … A2 … A3 …
* **Verify:** (each checkable AI answer, ✅/❌ and why)
* **Summary (3 bullets):**
* **Quiz question for Partner 2 (answer at the bottom of this file):**

## Station B (Partner 2)
* **Explore:**
  * **B1:**
    * Deterministic — Right: 100, Up: 0, Left: 0, Down: 0
    * Stochastic (1) — Right: 69, Up: 31, Left: 0, Down: 0
    * Stochastic (2) — Right: 67, Up: 33, Left: 0, Down: 0
  * **B2:** At Right π=0.50 the arrow points at s2 = .50 and s6 = .50. Meanwhile, at Right π=1.0 the arrow points at s6 = 1.
  * **B3:**
    * The value of the cell right next to the trophy = -1
    * The cell where the agent starts = -7
    * -8 means it would take 8 steps to reach the trophy
* **Verify:**
  * **#1:** ✅ Matches Slide 12 definitions of Vπ(s) & Qπ(s, a), Slide 11 3×3 grid (+10 at s9, 0.7/0.3 policy), and γ = 0.9 discount math (9.0, 7.29, 8.487 ≈ 8.49).
  * **#2:** ✅ Correct — AI said about 70 on average (not always exactly 70), matching my B1 stochastic runs (69 and 67 Right out of 100) because each sample is random under π.
  * **#3:** ✅ Correct — matches Slide 11 (Left and Down both have π = 0.00) and my B1 runs where Left and Down stayed at 0 every time.
* **Summary:**
  * **Policy (π) (Slide 11):** A policy decides how the agent acts—either deterministically (always picking the exact same action) or stochastically (sampling actions according to probabilities, so counts vary from run to run around the expected average).
  * **Value Functions (Vπ vs. Qπ) (Slide 12):** Value functions predict expected future discounted reward; Vπ(s) scores a whole state under policy π, while Qπ(s, a) scores taking a specific action a in state s first and then following π.
  * **Choosing Actions / Models (Slides 10–13):** With Q(s, a) you can directly pick the highest-scoring action (`argmax_a Q(s, a)`), whereas with only V(s) you need an environment model `P(s' | s, a)` to see which state each action leads to.
* **Quiz question for Partner 1:** On Slide 11, if you set the stochastic policy slider π(Right | s5) to 1.00, what happens to the arrows on the grid and how does it compare to the deterministic policy?

## Station C (Partner 1)
(same headings)

## Station D (Partner 2)
(same headings)

## Teach-backs
For each station: the claim the listener checked, slide, ✅/❌, listener's initials; the quiz answer and whether it was right.

* **Station A:**
* **Station B:**
* **Station C:**
* **Station D:**

## Catch the AI
* **Prompt:**
* **What the AI said:**
* **Why it's wrong (slide and numbers):**

## Exit ticket (each partner alone, no AI)
* **Partner 1:** E1 … E2 … E3 … E4 …
* **Partner 2:** E1 … E2 … E3 … E4 …

## Quiz answers
* **Station B Answer:** Only the Right arrow (`1.00` to `s6`) remains (the Up arrow disappears / goes to `0`), making it behave identically to the deterministic policy `π(s5) = Right`.
