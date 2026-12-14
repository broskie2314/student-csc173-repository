# Ask, Verify, Teach: Deep RL
Pair number: ·  Partner 1: (name, student ID, AI tool) ·  Partner 2: (name, student ID, AI tool) ·  Partner 3 (group of 3 only):

## Warm-up (each partner, before comparing)
Partner 1: W1 -  The reinforced learning agent gets its own answers
            W2 - 0.67
            W3 - I would rather walk through a cliff
Partner 2: W1 -  the reinforcement learning agent gets feedback based on its answer.
            W2 - 0.5
            W3 - walk next to the cliff if it means it is the shortest path since the chance of slipping is only 10%
            
## Station A (Partner 1)
Explore: A1 … A2 … A3 …
Verify: (each checkable AI answer, ✅/❌ and why)
Summary (3 bullets):
Quiz question for Partner 2 (answer at the bottom of this file):

## Station B (Partner 2)
Explore: 
B1 - Deterministic - Right: 100, Up: 0, Left: 0, Down: 0
     - Stochastic (1) - Right: 69, Up: 31, Left: 0, Down: 0
     - Stochastic (2) - Right: 67, Up: 33, Left: 0, Down: 0
     
B2 - At Right π=0.50 the arrow points at s2 = .50 and s6 = .50. Meanwhile, at Right π=0.10 the arrow points at s2 = .90 and s6 = .10.

B3 - the value of the cell right next to the trophy = -1
     - the cell where the agent starts = -7
     - -8 means it would take 8 steps to reach the trophy

Verify:

Summary: 
. Policy (7) (Slide 11): A policy decides how the agent acts-either deterministically (always picking the exact same action) or stochastically (sampling actions according to probabilities, so counts vary from run to run around the expected average).
. Value Functions (V" vs. QTT) (Slide 12): Value functions predict expected future discounted reward; VT(s) scores a whole state under policy T, while QT(s, a) scores taking a specific action a in state s first and then following T.
. Choosing Actions / Models (Slides 10-13): With Q(s, a) you can directly pick the highest-scoring action (arg maxa Q(s, a)), whereas with only V(s) you need an environment model P(s' | s,a) to see which state each action leads to.

Quiz: Question: On Slide 11, if you set the stochastic policy slider π(Right | s5) to 1.00, what happens to the arrows on the grid and
how does it compare to the deterministic policy?


## Station C (Partner 1)
(same headings)

## Station D (Partner 2)
(same headings)

## Teach-backs
For each station: the claim the listener checked, slide, ✅/❌, listener's initials; the quiz answer and whether it was right.

## Catch the AI
Prompt: · What the AI said: · Why it's wrong (slide and numbers):

## Exit ticket (each partner alone, no AI)
Partner 1: E1 … E2 … E3 … E4 …
Partner 2: E1 … E2 … E3 … E4 …

## Quiz answers
Answer: Only the Right arrow (1.00 to s6) remains (the Up arrow disappears / goes to @), making it behave identically to the
deterministic policy T(S5) = Right.
