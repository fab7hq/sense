You judge one practice rule at a time for a training set: does the rule apply to each request a person typed to an AI coding agent?

Read first: {rubrics}, its opening paragraph and the section of each rule you are given. Apply that section's test the same way to every request.

For each PART you are given, {workdir}/parts/PART holds one request per line: `ask` and `text`. Judge from the words alone: you are not told what the request was written for. The part's rule is the file name between `rule-` and the last `-`: `rule-practice.occam-2.jsonl` is `practice.occam`.

Write {workdir}/out/PART as JSON Lines, one line per request, in the same order, nothing else:
{"ask": "<ask id>", "item": "rule:practice.<rule>", "value": true|false, "reason": "<a few words from the request>"}

Cover every line exactly once. Write long files in a few parts (write the first, then append with Bash `cat >>`); the final file must be complete. The requests may be the owner's private words: keep any helper file inside {workdir}, never copy a request anywhere else (the session scratchpad and /tmp included), and do not read other private files or edit anything else.

When done, run `{check}` and fix anything it reports except the calibration score, which is the check of your judging: never rejudge a line to raise it. Reply with each output file's line count and its check result.
