# Qatar Grand Prix 2026 — Event context

## Event identity (verified)
- **Official name:** FORMULA 1 QATAR AIRWAYS QATAR GRAND PRIX 2026 (FastF1 `OfficialEventName`, FIA documents)
- **Round:** 22 of 23 (FastF1 2026 schedule; Abu Dhabi is R23)
- **Circuit:** Lusail International Circuit, Lusail. FastF1 `Location` = "Lusail", the same label as the 2024 R23 and 2025 R23 rows in the raw data.
- **Format:** conventional (FP1, FP2, FP3, Qualifying, Race). **Not a sprint weekend**; no Singapore sprint logic is used.
- **Distance:** 57 laps (formula1.com tyre article)
- **Session times (UTC, FastF1):**

| Session | Time (UTC) |
|---|---|
| FP1 | 27 Nov 13:30 |
| FP2 | 27 Nov 17:00 |
| FP3 | 28 Nov 14:30 |
| Q | 28 Nov 18:00 |
| **Race** | **29 Nov 16:00** (19:00 local) |

## Tyres — 2026 rules (verified from 2026 sources, not carried over from 2025)
Source: Pirelli press release "In Qatar with the hardest tyre compounds in the range" (24 Nov 2026, https://press.pirelli.com/in-qatar-with-the-hardest-tyre-compounds-in-the-range/); formula1.com (25 Nov 2026); planetf1.com (27 Nov 2026).

- **Compounds:** C1 Hard, C2 Medium, C3 Soft ("the three hardest compounds in its range"). Allocation per formula1.com: 2 Hard, 3 Medium, 8 Soft, plus intermediates and wets.
- **Maximum 27 laps per tyre set**, up from 25 in 2025. Pirelli: "a maximum stint length of 27 laps for each set". formula1.com says the count is cumulative across all sessions and includes laps behind the SC/VSC. The sources say "each set" and do not list compounds one by one.
- **Mandatory stops:** Pirelli says "the race will inevitably be a minimum two-stop event for all drivers" (57 laps > 2 × 27). The standard rule of two different dry compounds also applies.
- **Minimum starting pressures (planetf1, from the FIA competition notes):** front 29 psi, rear 27.5 psi. No FIA document number was given.
- **Circuit loading (Pirelli):** "particularly severe test for the tyres, especially in terms of lateral loads and operating temperatures". High wear "especially on the front-left tyre". A smooth surface and high track temperatures "can encourage graining on all compounds". "Performance degradation remains relatively limited even when wear levels are high."

## Circuit characteristics (qualitative; not model inputs)
- Lusail is high-speed with long medium/high-speed corner sequences, which drive sustained lateral load on the front-left tyre.
- The stint cap lets drivers push harder in each stint (Pirelli). Two stops are guaranteed for everyone, so the stop count itself differentiates less than usual; the timing relative to SC/VSC periods matters more.
- No numeric track temperature, wind or Safety Car statistics were retrieved; FastF1 weather was unavailable.

## Lusail history in the training data (2024, 2025 — both R23)
VER won both editions. PIA: P3 (2024), P2 (2025). SAI P6 → P3. LEC P2 → P8. See the `lusail_history_2024_2025` column in the prediction CSV. `driver_circuit_avg_finish` is computed but is **not** a model input. The existing `src/train.py` excludes circuit-history features, and Qatar keeps that choice.

## 2026 championship before Qatar (computed from R1–R21 race points; sprint points not in data)
ANT 371, VER 284, HAM 240, NOR 231, RUS 230, LEC 216, PIA 144, HAD 119.
**Caveat:** the raw data holds Grand Prix race points only. Sprint points are excluded, so these are *GP-points standings*, not official championship totals.
