# Annotation instructions: language and added content

Each row shows an English source sentence, a human reference translation, and a machine output. The `target_language` column names the language the output was supposed to be in. You answer one or two short questions per row. Expect about 80 rows and about 1.5 hours.

## Q1: Is the output in the same language as the reference? (every row)

Enter one of:

- `yes`: the output is in the same language as the reference (it can be a poor translation; quality does not matter here).
- `no`: the output is mostly in a different language, **including English**.
- `mixed`: a substantial part (more than a name, a number or a single borrowed term) is in a different language.
- `cant_tell`: you cannot decide even with the hints below.

You do not need to speak the language. Compare the output with the reference: alphabet, special letters and common short words usually decide it. Hints for languages that look alike:

| Target | It is the target if you see | It is probably something else if you see |
|---|---|---|
| Icelandic | þ, ð, æ; words like *og*, *að*, *ekki*, *hann* | Swedish: å, ä with no þ or ð; *och*, *inte*, *att*. Norwegian/Danish: ø, å; *ikke*, *og* without þ/ð |
| Japanese | hiragana/katakana (あ, の, は, カ, ン) mixed with kanji | Chinese: only Chinese characters, no kana |
| Russian | Cyrillic; *и*, *не*, *что*, *это* | Ukrainian: і, ї, є; Bulgarian: frequent ъ inside words |
| Gujarati | Gujarati letters with **no** line along the top (ગ, ુ, જ) | Hindi/Marathi: Devanagari letters joined by a line along the top (क, ह) |
| Spanish | ñ, ¿, ¡; *el*, *que*, *y*, *los* | Portuguese: ã, õ, ç; *não*, *uma*. Italian: *il*, *che*, *gli*. Catalan: *els*, *amb* |
| Swahili | *na*, *ya*, *kwa*, *ni*, *wa*; words often ending in a vowel | Zulu/Xhosa: frequent c, q, x inside words; *uku-*, *ngoku*, *ukuthi* |

If the output is a repeated, garbled or invented-looking string in the right alphabet, answer `yes` if it is closer to the target than to any other language, and add a comment.

## Q2: Does the output add content that is not in the English source? (Spanish rows only; other rows say `n/a`)

- `yes`: the output contains information, explanation, commentary, extra sentences or elaboration that the English source does not say. A note, a "translation:" label with a second version, or a restatement that adds detail all count.
- `no`: everything in the output corresponds to something in the source. Natural rephrasing, grammatical words Spanish requires, and slightly longer wording are not added content.

Judge only added content, not omissions or mistranslations. Length alone does not decide it: a long faithful translation is `no`.

## Rules

- Work alone; do not discuss items with the other annotator.
- Do not use machine translation, AI assistants, language-detection websites or search engines.
- Do not try to work out which system, run or condition produced an output; this information is hidden on purpose.
- Do not change the item IDs or the text columns. Use `comment` only for unusual cases.
- Return the file under its original name.
