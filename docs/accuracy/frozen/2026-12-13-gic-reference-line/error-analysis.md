# Newport GIC forecast errors

The highest probabilities in the five false-alarm windows came from three releases.
Both 2 August warnings
used the 16:00 UTC release, when the available hour had mean Bz −13.3 nT.
The modelled current had already peaked locally at 0.3701 A at 15:48 UTC.
It stayed below 1 A throughout both warnings and the surrounding six hours.

On 10 October the missed window began at 15:00 UTC. The highest pre-window
probability was 0.083%, and the 14:00 UTC release gave 0.026%. The two strongest
retrospective signals in the L1 minutes with estimated arrival in the window
were 56.9 nPa at 15:03 UTC and Bz −28.9 nT at 16:24 UTC. With the replay's
receipt delay they became available at 15:19 and 16:40 UTC. The modelled
Newport peak was 1.2304 A at 17:39 UTC. The first warning came at 18:00 UTC
for later windows. The 20:00 UTC release raised both probabilities to about
66%. Their peaks stayed below 1 A.

| UTC window start | Peak (A) | Max forecast | Earlier L1 inputs | Earlier Newport inputs |
| --- | ---: | ---: | ---: | ---: |
| 2 Aug 18:00 | 0.1214 | 29.16% | 2.44% | 0.88% |
| 2 Aug 21:00 | 0.0706 | 28.38% | 2.44% | 0.88% |
| 10 Oct 15:00 | 1.2304 | 0.083% | 0.126% | 0.055% |
| 10 Oct 21:00 | 0.6246 | 66.37% | 8.55% | 0.80% |
| 11 Oct 00:00 | 0.2477 | 65.51% | 8.55% | 0.80% |
| 11 Oct 03:00 | 0.2046 | 25.21% | 4.99% | 0.74% |

The last two columns replace one group at a time with the last complete release
24–30 h earlier. Either substitution lowered the five peak warning probabilities
below 20%. Replacing only the coupling feature lowered them to 3.8–5.9%.
These are conditional model sensitivities. The arrival calculation assumes
a straight 1.5 million km path at the measured speed. [Per-release inputs, timing and sensitivities](error-windows.json).

The cases support testing minute-level updates within the active window and
shorter retention of recent L1 and Newport conditions. They do not establish
whether either change improves previously uninspected events.

## Event catalogue

The catalogue has 86 episodes at or above 1 A across 71,519 complete Newport
windows between 2000 and 2026. The peak window had Kp below 6 in 13 episodes.
In 12 episodes every recorded interval had Kp below 6. Consecutive
exceedance windows form one episode. The catalogue marks where missing data
may hide its start or end. The 2025 data cover January–September. The 2026
control period ends on 25 November UTC.

The 63 episodes before 2017 predate the direct model's fit. The catalogue
distinguishes those from the fitted years, 2025 selection and 2026 verification.
Native L1 coverage needs checking for each candidate event. Earlier periods also
contributed to the Kp screening table, so they cannot serve as a blind test of it.
The continuous control archive includes quiet windows with a complete modelled
current series. The annual 2000–2024 inputs each restart the six-hour warm-up,
which leaves additional year-opening gaps. It is available locally as
`data/revalidation/gic-newport/newport-complete-windows.parquet`.

[Episode CSV](newport-episodes.csv) · [Coverage and checksums](newport-episodes.json)

Reproduce with `notebooks.workflows.revalidation.gic_error_analysis` by passing
`data/revalidation/gic-newport` and an output directory.
