# Understand the data before analyzing it

Working Data supports Table, Map, and Split exploration. Dataset review confirms the meanings that file parsing and heuristics cannot know.

## Guided example: Follow along with a survey file

Your CSV has participant_id, response, age, condition, and wellbeing_score. Some participants contributed more than one response.

1. Choose New project from file and open the CSV. NLPsych moves directly to Working Data.
2. In Table view, check that columns and missing values look plausible. In Split view, click several map points and confirm that the corresponding text is focused in the table.
3. Treat the automatic map as a preliminary orientation only; it is labelled preliminary and is not saved.
4. Click Start review. Confirm response as text, participant_id as the grouping/identifier variable, wellbeing_score as an outcome if that matches your design, and the language of response.
5. Resolve genuine warnings, then Finish review. NLPsych returns to Working Data.

> **What this establishes:** You now have reviewed column meanings and, when requested, a first reusable text representation. No topic or predictive result has been inferred yet.

## After a new upload

The local application opens Working Data immediately. If a text field and a compatible local model are available, it prepares a provisional PCA map asynchronously while the participant/text table remains usable.

- Table shows loaded records; the full-data table retains every column.
- Map shows an existing saved projection when one exists, otherwise an explicitly preliminary unsaved preview.
- Split links point selection to the corresponding table record using canonical observation identities.
- A preliminary map is exploratory and review-incomplete; it is not a verified or saved representation.

## What Dataset review confirms

- Variable roles, including text, outcomes, identifiers, questionnaire items, and ordinary predictors.
- Text language when detection is uncertain or a suggestion still needs confirmation.
- Duplicate rows, repeated participant identities, missingness, item-family suggestions, and other diagnostics requiring judgment.
- The first reusable text representation when its model and length-handling choices are ready.

> [!NOTE]
> **No artificial checklist.** If no finding needs a decision, review should say so. Finishing review returns you to Working Data.

## Check the unit, missingness, and coding

Before creating a representation or model, decide what one row means. If participants contribute several texts, the participant identifier may need to define groups in later validation. Inspect blanks, impossible values, category spellings, and outcome coding rather than assuming that a successfully parsed column is scientifically ready.

> [!WARNING]
> **Repeated observations.** Rows from the same participant are not independent merely because they appear on separate lines. Record the grouping variable during review so later analyses can preserve the intended boundary.

## Observation identity matters

Row numbers are not treated as scientific identity. Linking among maps, tables, predictions, and saved objects uses canonical observation IDs, which protects selection when views are sorted, filtered, paged, or reopened.
