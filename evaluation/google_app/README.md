# Human evaluation in Google Apps Script

Use the [sampling command in the main README](../../README.md#human-annotation-and-agreement)
once. It freezes the anonymous IDs, texts and presentation orders for both
phases. The same 10 jets appear for every participant in the first phase.
Decide whether to add the 10 reserve jets based on annotator availability
before comparing ratings. Record the decision and use the same final set
for everyone in the comparison.

## Set up the workbook

1. Create a fresh private Google spreadsheet for the study. Open its bound
   Apps Script project and copy in [Code.gs](Code.gs) and [Index.html](Index.html).
   Save and reopen the spreadsheet. Choose **Narrative Study → 1. Initialise
   sheets**. The initial mode uses two synthetic demo items. Use a separate
   workbook for a demo with participants.
2. Replace the contents of the **Narratives** and **Orders** tabs with the
   corresponding CSVs from `$SET/app/`, including their headers. Import as
   comma-separated text with automatic conversion of numbers, dates and
   formulas disabled. Keep **Annotators** and **Responses** empty apart from
   their headers. Keep `KEY.csv` local.
3. In **Config**, set `mode` to `study`, choose a unique `study_id` such as
   `uniform500-v1`, set the coordinator contact, and leave `include_reserve`
   at `FALSE`. Keep enrollment open. Choose **Narrative Study → Check dataset
   and progress**. Expect 30 active items. The app verifies the texts and
   orders against the fingerprint exported by Python.
4. Deploy the web app as the owner with link access for participants. Share
   only the web app URL. Ask each participant to use the same device, browser
   and browser profile every time, keep site data and avoid private browsing.
   Each participant should note their displayed ID. A new browser session
   without the stored token creates a different ID. The link allows open
   enrollment and cannot establish a person's identity.

## Continue the study

Python defines the order for each slot. A001 uses slot 1, A002 slot 2 and so
on. Additional sessions cycle through the slots. Check participant IDs and
assignments before analysis, especially if someone switched browsers. The
private **Annotators** tab holds session tokens. Never export it for analysis.

Each submission saves three integer scores. Comments are optional. No break
is forced. To extend the study, set only `include_reserve` to `TRUE` in
**Config**. Participants reopen the same URL with the same browser profile.
A participant with 30 saved items resumes at item 31 of 60. Participants with unfinished
first phases continue where they left off. Keep the setting enabled once
anyone has started the extension. Changing texts, order, study ID or rubric
invalidates the original assignment.

## Export and compare

Download **Responses** as a CSV and keep a separate copy for each phase.
Use the [import and agreement commands](../../README.md#human-annotation-and-agreement)
with `--set "$SET/initial"` for the first 30 responses per person or
`--set "$SET"` for all 60. Use separate CSV filenames to retain both snapshots.
Select the actual participating experts by their IDs, including the third
if present. Without `--annotators`, every respondent in the CSV is included.
The importer checks study, rubric, dataset, ID, assigned position, completeness
and scores. It refuses to overwrite an existing set of human ratings.
Keep the original export for timestamps and any optional notes.

Treat results from the open study as pseudonymous. Keep the workbook and
exports private. A participant who loses browser storage should contact the
coordinator before starting again.
