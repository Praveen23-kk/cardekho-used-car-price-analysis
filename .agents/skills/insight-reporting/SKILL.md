---
name: insight-reporting
description: 'Turn analysis and model results into a clear, honest report: answer first, ranked findings with evidence and confidence, limits and next steps. Use as the last step before replying to the user.'
---

# Insight reporting

Goal: the reader can act on the result and knows how far to trust it.

## Before writing: final checks

- Every gate in the run log is marked passed, or the gap is stated in the report.
- Each claim points to a number, table or chart produced in this run.
- Each score carries its split, metric and uncertainty.
- The test set was scored once, after all choices.
- Anything not executed is marked unverified.

## Structure

1. **Answer.** Two or three sentences. What the data says about the question, and the single most useful number.
2. **Data.** Source, rows, period, what one row is, known defects.
3. **Findings**, ranked by consequence. Three to seven. Each:
   - Claim in plain language.
   - Evidence: the number or chart, with sample size.
   - Effect size in real units.
   - Confidence: high, medium or low, and why.
   - What it means for the decision.
4. **Model results** (if a model was built).
   - Primary metric ± standard error, validation scheme, test score.
   - Comparison with the dummy baseline and the simple model.
   - What the model relies on, in words.
   - Where it is weak (segments, ranges).
5. **Limits.** What was not checked. Assumptions. Where the result should not be applied.
6. **Next steps.** The two or three actions with the highest expected value.

## Wording

- Lead with the result, not the method.
- Plain words. Define any term the reader may not know. Give units.
- "Is associated with", not "causes", unless there was an experiment.
- Round to the precision the data supports. If the standard error is 0.02, do not print four decimals.
- Give sizes of groups next to group averages.
- Say "I did not run this" when that is true.
- Separate what was measured from what is inferred.

## Charts and tables

- One message per chart; put the message in the title.
- Label axes with units. Start bar charts at zero.
- Show uncertainty (error bars, intervals) where it changes the reading.
- Tables for exact values and comparisons; prose for reasoning.

## Guardrails

- Do not present a test score that influenced any modelling choice as an unbiased estimate.
- Do not present importance or correlation as causal effect.
- When predictions affect people, report performance by subgroup. Training data can carry historical bias, and a model can reproduce or amplify it.
- Keep personal data to the minimum needed. Do not copy sensitive fields into reports.
- If the data cannot support the question, say so and name the data that would.
- State who could be harmed by errors in each direction (false alarms, misses) when the stakes are real.

## Short-form answer (for a single question)

Skip the full structure. Give the answer, the one fact that supports it, and the caveat that matters.

## Template

```
## Answer
...

## Data
...

## Findings
1. Claim - evidence - effect size - confidence - so what
2. ...

## Model (if any)
| Model | Metric ± SE (CV) | Test |
Baseline:                Chosen:

## Limits
...

## Next steps
1. ...
```
