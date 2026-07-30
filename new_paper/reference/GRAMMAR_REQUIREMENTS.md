# Grammar requirements

These rules apply to all prose in the paper. They are in addition to the URTC and IEEE formatting
rules in this folder.

## Words

- Use one name for one thing. Do not call the same item by two different names.
- Use the short common word.

| Use | Not |
|---|---|
| start | begin, commence, initiate |
| use | utilize, leverage |
| help | facilitate |
| make sure | ensure |
| before | prior to |
| after | subsequent to |
| about | regarding, concerning |
| get | obtain, acquire |
| show | demonstrate |
| also | additionally, furthermore, moreover |

- No marketing adjectives. Do not write seamless, robust, powerful, cutting-edge, effortless,
  world-class, next-generation, or revolutionary.
- Use American spelling.

## Verbs

- Use active voice. Write "the parser reads the file", not "the file is read by the parser".
- Use a verb for an action. Write "analyze the log", not "perform an analysis of the log".
- Do not stack auxiliaries. Do not write "it is important to note that this may help to improve".
  Write "this improves X".
- Do not use an "-ing" main verb where a simple tense works.

## Sentences

- Write one instruction per sentence.
- Cap an instruction at 20 words.
- Cap a descriptive sentence at 25 words.
- Do not use contractions.
- Use articles. Write a, an, the, this, these.

## Punctuation

- No semicolons. Write two sentences.
- No em-dashes. Use a comma.

## How these rules meet the URTC rules

URTC 9(d) requires third person in the body. That rule bans "we" and "our". The active voice rule
above can pull the other way, because writers drop into passive voice to avoid first person.

Resolve the conflict by giving the sentence a real subject. Name the paper, the method, or the
thing that acts.

| Write | Not |
|---|---|
| This paper compares 13 representations. | We compare 13 representations. |
| This paper compares 13 representations. | 13 representations were compared. |
| The LLM emits 89 band-math programs. | 89 band-math programs were emitted by the LLM. |
| LDA scores the highest AUC on both protocols. | The highest AUC was scored by LDA. |

The abstract has one further rule from the IEEE template. It allows no math and no symbols. Write
the numbers as plain text.
