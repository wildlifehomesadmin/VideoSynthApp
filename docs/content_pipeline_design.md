# Content Pipeline Design — Wildlife Homes YouTube Automation

> Living design doc. Captures the decisions behind extending VideoSynthApp from a
> presence-detection clipper into an autonomous, story-aware content pipeline
> (daily Shorts + weekly long-form episodes). Nothing here is built yet — this is
> the agreed design as of the discussion, not the current code.

## The core problem this solves

The existing pipeline detects **presence** ("is a bird in frame?"). That was the
right signal when boxes were empty and a bird showing up *was* the event. Once a
bird occupies a nest, presence is constant and carries no information — a naive
run returns ~24h of "bird present." The pipeline stopped being run nightly for
exactly this reason.

The fix is to move the signal from **presence** to **change** and **narrative
context**: what phase of the nesting cycle a box is in, and what changed today
relative to that box's own history. Every downstream layer exists to turn an
expensive open question ("what's the story in 24 hours?") into a cheap constrained
one ("which of these ~30 known moments, inside a known chapter, ranks highest?").

## Nesting cycle — the phase model

The season at each box follows a repeating cycle. This is the backbone of the
whole system: each phase has a distinct **signal signature** (so the system can
infer the current phase from data), distinct **money shots** (so it knows what to
look for), and the **transitions between phases are the story beats**.

It is a **cycle, not a line** — after `EMPTY` a box can re-enter `PROSPECTING`
(second brood or a different bird). Identity is never assumed (see "Identity" below).

| # | Phase | What it looks like on camera | Key signals | Money shot / story beat |
|---|-------|------------------------------|-------------|-------------------------|
| 1 | **Prospecting** | Brief, sporadic visits to inspect the box; may be multiple birds/pairs; box otherwise empty | Presence detection (works as-is — box is empty) | First visitor = season's opening scene |
| 2 | **Nest Building** | Repeated material deliveries (grass/moss/twigs in beak), short stays, over days–weeks | High visit frequency, short stays; outside cam shows material in beak | First material delivery = "she's chosen the box" |
| 3 | **Cup Shaping** | Bird presses body into nest and rotates to form cup; lines with soft material. Often overlaps late building | **Motion energy** high while **count unchanged** (distinctive wiggle/rotate) | Cup forming |
| 4 | **Egg Laying** | ~1 egg/day, usually at dawn; female does NOT sit through the day until clutch nearly complete — box looks near-empty for hours | Eggs sit **visible and unattended** → egg counting is EASY here | Daily clutch count climbing 1,2,3,4… (free daily beat) |
| 5 | **Incubation** | Long still sitting (~12–14 days); egg-turning blips; brief off-nest breaks; male may feed sitting female | Near-zero motion = "confidently skip"; 1→0 = egg-check glimpse; 1→2 = mate-feeding | Suspense carried by state ("day 11 of 14"), not footage |
| 6 | **Hatching** | Spreads over ~1–2 days; parents carry eggshell halves out; faint peeping under brooding parent | Outside cam catches white shell in beak; **audio** change often precedes visual | **Biggest beat of the season** — judge everything when hatch is near |
| 7 | **Nestlings** | Feeding rate climbs steeply (can exceed 100–300 visits/day); fecal-sac removal; late-stage hole-peeking | Count transitions frequent; audio (begging) grows louder over days | Hole-peeking = premium footage + "fledge imminent" signal |
| 8 | **Fledging** | Usually fast — often all chicks in one morning, each departure seconds long | Outside-cam departures; preceded by hole-peeking | Highest-value, hardest-to-catch moment |
| 9 | **Empty** | Box quiet; cycle ended (for any of several reasons — see Outcomes) | Sustained absence of activity | Cycle close; may loop back to Prospecting |

### Phase-specific notes that break naive assumptions

- **Egg Laying looks like abandonment but isn't.** The box goes quiet and near-empty
  during the day because the female isn't incubating yet. Do NOT read "quiet after
  building" as failure. Bonus: this is the *easiest* time to count eggs (unattended).
- **Incubation's near-zero motion is a feature** — it's the signal that lets the
  system confidently say "nothing happened here, skip it."
- **Second broods:** the state machine must not treat `EMPTY` as terminal, or it
  goes blind to a box becoming active again. Framing is "the box became active
  again," never "she's back."

## Generalized change model (the operating principle)

We do **not** enumerate specific reasons ("wren = predation", "quiet = abandonment")
in logic. Every phase change, stall, or failure reduces to a **generalized model
with two axes**, and the reason is a *correlation* of them — suggested by the system,
confirmed by a human. This keeps the code from ever needing an exhaustive list of
causes, and lets unforeseen causes still surface as "anomaly + whatever was seen."

**Axis 1 — Timing anomaly.** Each phase has a species-expected duration range.
Compare actual vs. expected; the *direction* classifies the failure without naming
the cause:

- **Runs longer than expected (stalled)** → *passive* failure signature.
  Examples: stuck in Egg Laying → likely abandoned; incubation past expected hatch
  → likely failed-to-hatch; building that never progresses to cup/eggs → likely a
  wren dummy nest or a lost site.
- **Ends abruptly, far earlier than expected** → *active* failure signature.
  Example: Egg Laying ends the same day eggs are pecked → destruction/predation.

**Axis 2 — Observation tags.** A controlled-but-extensible vocabulary of notable
things the vision layer flags in a window (see the observations table in the data
model). These are *evidence*, catalogued but never self-interpreting.

**Reason = correlation of the two.** "Laying ended abruptly" (anomaly) + "wren seen
during laying" (observation) → `suggested_outcome = predated(avian)`, high confidence.
A lone wren sighting with **no** timing anomaly stays a low-confidence flag — because
a wren merely *visiting* is not proof. Confidence comes from the two axes agreeing,
not from any single observation. This is the honest, and more robust, result.

Why generalized beats enumerated here: the list of causes (mammal, snake, wren,
sparrow, abandonment, infertile clutch, weather, human cleanout…) is unbounded and
most causes share the same *observable signature* anyway. Two generic axes cover all
of them, and the code contains **no** `if wren: outcome = predated` branching.

## Cycle outcomes — why a cycle ended (human-owned)

When a box goes `EMPTY`, the **reason** is a separate concern from the phase. The
vision layer cannot reliably determine cause, so **outcome is a human-labeled field
that the system pre-fills as a low-confidence suggestion.**

Detectability of causes:

- **Detectable → system may suggest (with confidence):**
  - **Fledged (success)** — inferred from *sequence*: reached Nestlings → hole-peeking
    → departures over a morning → quiet. High confidence.
  - **Human removed (cleanout)** — a hand in the box / abrupt full→empty in daylight.
    Important to catch so it isn't misread as disaster.
  - **Predator at entrance** — non-target animal (squirrel, snake, larger bird, cat)
    at the hole. Detectable *as an event*, but "predator visited" ≠ "predation caused
    failure."
- **Weakly detectable → suggest low-confidence only:**
  - **Abandonment** — "activity stopped and didn't resume," but that also matches
    incubation quiet / laying pauses / cleanout. Only diagnosable retroactively over
    many days.
  - **Predation event itself** — usually at night, off-camera, or seconds long; you
    see the *after*, not the act.
- **Essentially undetectable from footage:**
  - **Failed to hatch / infertile clutch** — nothing visibly happens; incubation just
    runs past the expected hatch date. Signal is *a beat that failed to occur*
    ("hatch overdue"), never a positive confirmation of cause.

### Design conclusion for outcomes

- A **cycle** record ends with an **`outcome`** field, human-owned. Values:
  `fledged / abandoned / predated / failed_to_hatch / human_removed / unknown`.
- Default `outcome = unknown` until evidence or a human sets it.
- The system writes **`suggested_outcome` + confidence** from observable signals,
  plus **anomaly flags** for review, e.g.:
  - "hatch overdue by N days"
  - "predator seen at entrance <timestamp>"
  - "abrupt nest disturbance <timestamp>"
- **Narration stays honest:** the channel says "the box went quiet" unless a human
  has confirmed why. The system reports *what it saw*; a human owns *what it means*
  when footage can't prove it.

## Identity — never assumed

The cameras cannot identify individual birds (no banding/ID). "The same female
returned" is a claim the software must never make. Renewed activity after emptiness
is described as **"the box is active again"**, not "she's back." This mirrors the
outcome principle: report observations, not inferences the footage can't support.

## Nest-emptying between broods (husbandry — owner's decision)

Whether the owner cleans out the box between broods is a husbandry choice, not a
software decision. Its only relevance here is how it changes what the camera sees:

- **Cleaned between broods:** sharp full→bare reset = strong, unambiguous "cycle
  ended" signal; easiest case for the state machine.
- **Not cleaned:** second brood may be built *on top* of the old nest; "building"
  signal is subtler (height/rearrangement rather than bare-box→material). State
  machine leans more on *renewed visit activity*.
- **Either way:** the cleanout itself is a visible event (hand in box / abrupt
  full→empty) and must be recognized as **maintenance**, not misread as predation or
  abandonment (which produce a similar "disturbed / birds gone" signature). Needs an
  explicit rule so a cleanout doesn't generate a false "something went wrong" beat.

**Owner's default practice:** clean out between broods (normally). So the assumed
transition between cycles is `EMPTY → (human cleanout event) → EMPTY(bare) →
PROSPECTING`. The bare-box reset is the expected, strong "cycle ended, watch for a
new one" signal. Exceptions happen ("we'll see how it ends"), so the state machine
must still handle a second brood built on top of an un-cleaned nest as a fallback.

## Species scope

Four species have been seen using these boxes. Their biology differs enough that the
phase-timing constants (used for "hatch overdue," "fledge imminent," expected phase
durations) should be **per-species where the species is known**, falling back to a
generic songbird range otherwise. Determining *which* species occupies a box in a
given cycle is itself a judgment-layer task (vision on clear frames + nest-material
style), recorded on the cycle record.

> ⚠️ Timing values below are approximate ranges for planning and MUST be verified
> against a reliable source (e.g. Cornell NestWatch / Birds of the World) before
> being hard-coded as thresholds. They vary by region, latitude, and season.

| Species | Clutch (typical) | Incubation | Nestling (to fledge) | Broods/yr | Notes affecting detection |
|---------|------------------|------------|----------------------|-----------|---------------------------|
| **Eastern Bluebird** | 3–5 | ~13–14 d | ~17–21 d | 2–3 | Multi-brood is the *norm* — expect `EMPTY → Prospecting` loops in-season |
| **Tree Swallow** | 4–6 | ~14–15 d | ~18–22 d | usually 1 (occ. 2) | Feathers used heavily in cup lining; single brood means `EMPTY` more likely terminal for the season |
| **Nuthatch** (White-/Red-breasted) | 5–8 | ~12–14 d | ~18–26 d | usually 1 | Longer, more variable nestling period; Red-breasted smears sap around the entrance hole (a distinctive, possibly detectable behavior) |
| **House Wren** | 5–8 | ~12–15 d | ~15–17 d | often 2 | **See conflict note below** |

### House Wren caveat (affects outcome labeling)

House Wrens are aggressive nest-site competitors and this directly affects the
outcomes model:

- They build **"dummy nests"** — filling one or more boxes with loose sticks without
  completing them. On camera this looks like **Nest Building that stalls and never
  progresses to cup/eggs**. The state machine must not treat a stick-filled box as a
  guaranteed active cycle; a "building stalled, no progression" pattern is a valid,
  expected non-outcome.
- They may **puncture/remove eggs** or evict other species' nests. This is a real
  **predation-like failure cause** for the *other* box occupants and a legitimate
  (if unpleasant) story event. It means a `predated`/`abandoned` outcome at a
  bluebird/swallow box can have an avian, not mammalian, cause — the system should
  not assume "predator = mammal."
- Practical impact: keep `outcome` human-owned (as already decided). A wren-driven
  failure is exactly the kind of cause the vision layer might see *an* event for
  (small brown bird repeatedly entering a box that isn't its nest) but cannot
  conclusively attribute. Flag, don't conclude.

## Open threads (to be resolved as design continues)

- Exact per-phase signal thresholds (count-transition rules, motion/audio baselines).
- How phase inference is computed nightly and how transitions are confirmed.
- Verify the species timing constants against Cornell NestWatch / Birds of the World
  before hard-coding them (see warning in Species scope).
- How the occupying species is determined per cycle (vision + nest-material style).
- Data model / catalog schema (clips, tags, cycles, phases, beats, posting state).
