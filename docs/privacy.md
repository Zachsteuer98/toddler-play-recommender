# Privacy

The people described in a play log are too young to consent to it. Collect little and share less.

## What the software does

- Runs locally, with no network calls, accounts or telemetry.
- Has no fields for names, birthdays, places, photos or notes.
- Rejects timestamps with a UTC offset, which would hint at a location.
- Uses pseudonyms such as `child-1`.
- Discards unrecognised columns when importing a spreadsheet.
- Writes only aggregates to model cards: no dates, ids or rows.

## What it cannot do

- **Recognise a real name** used as a `child_key` or an activity name.
- **Make a log anonymous.** Exact times and ages can identify a family to someone who knows them.
- **Protect files on your disk.** Use disk encryption and normal account security.
- **Remove private information from a trained model.** Treat a model like the log behind it.

## Handling your own data

1. Keep logs in `private/`, which git ignores, or outside the repository.
2. Leave out surnames, venues and neighbourhoods: write "playground", not its name.
3. Delete the original spreadsheet export after importing it.
4. Run `toddler-play validate` and `git status` before committing.
5. Delete old logs and models you no longer need, and retrain after deleting events.

If private data is ever pushed, make the repository private first, then rewrite its history. A new
commit that deletes the file is not enough, and copies may already exist.

## Multiple families

Combining data from several families is not supported. It would need informed consent, access and
deletion processes, and a legal review covering children's data. See the [roadmap](roadmap.md).
