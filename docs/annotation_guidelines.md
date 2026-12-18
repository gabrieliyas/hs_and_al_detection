# Annotation Guidelines — Custom Contextual Dataset

> **Revision note (29 November 2026).** The previous version told annotators to
> "assign exactly one label". The dataset, however, records two independent
> binary judgments per post (`HS` and `AL`), and the three-class `label` is
> derived from them. This version describes the recorded procedure. It also
> separates the *indicator* definitions (what annotators judge) from the
> *class* definitions (what the derived label means), adds the `context_type`
> taxonomy and the `target_group_attribute` field that the dataset already
> contains, and moves reporting of agreement statistics to Chapter IV.
> The consolidation procedure in Section 3 was confirmed on 1 December 2026.
>
> **Revision note (6 December 2026).** Section 1.1 was clarified and a new
> Section 1.5 relates the indicators to the Chapter II definitions. The `AL`
> wording is **unchanged** from the version the annotators applied: it counts
> demeaning mockery, with or without a crude word. A narrower, wording-based
> `AL` was considered on 4 December and withdrawn, because the posts already
> labelled `AL` include many with no abusive word or phrase (a sample drawn on
> 6 December), so the narrower text would not describe the data. The `HS`
> clarifications (humour does not exempt an attack on a protected attribute,
> Fortuna & Nunes, 2018; an individual attacked because of group membership
> counts) restate the existing criterion and do not add a new one. The
> consolidation procedure (Section 3) is unchanged.
> **[TO CONFIRM before submission: that the three annotators worked from this
> `AL` wording. The difference from the benchmark's wording-based definition is
> disclosed in Chapter III (3.4.3) and quantified in Chapter IV.]**

## 0. What is recorded for each post

| Field | Values | Recorded by | Section |
|---|---|---|---|
| `HS` | 0 / 1 | All three annotators, independently | 1.1 |
| `AL` | 0 / 1 | All three annotators, independently | 1.2 |
| `context_needed` | 0 / 1 | All three annotators, independently | 2.1 |
| `label` | N / AL / HS | **Derived** from `HS` and `AL`; not judged directly | 1.4 |
| `context_type` | taxonomy (see 2.2) | Single annotator | 2.2 |
| `target_group`, `target_group_attribute` | see Section 4 | Single annotator | 4 |

`collection_method`, `keyword_used`, and `post_date` are recorded when the post
is collected. They are not annotator judgments.

**Terminology.** `HS` and `AL` are binary *indicators*; their values are 0 or 1. `label` is the derived three-class variable, and its values (`N`, `AL`, `HS`; written *Nonofensif*, *Bahasa Abusif*, *Ujaran Kebencian* in the agreement sheet) are the *classes*. Annotators assign indicator values only; they never choose a class. Note that `HS` and `AL` name both an indicator (a column) and a class code, so state which one is meant. In Indonesian text, *ujaran kebencian* (hate speech) and *bahasa abusif* (abusive language) follow Chapter II, Sections 2.1.5 and 2.1.6.

Read the target post together with as much of the available parent-message
context as you need (see Section 2 for when context is needed). Make the
`HS`, `AL`, and `context_needed` judgments independently of one another, except
where a rule below says otherwise.

## 1. Label judgments

### 1.1 Hate speech indicator (`HS`)

Set **`HS` = 1** if the post attacks, demeans, or expresses hatred toward a
group, or toward an individual because of membership in a group, specifically
on the basis of a protected attribute — religion, ethnicity/race (including
descent or national origin), gender or sexual orientation, disability/physical
condition, or a comparable protected-group characteristic. The attack may be
explicit, or apparent only once context is taken into account (e.g., coded
language, escalation, or a resolved ambiguous reference), and it may be subtle.
Incitement to violence is not required: attacking, demeaning, or expressing
hatred is enough.

**Humour does not change the judgement.** A joke, satire, or humorous framing
that attacks or demeans people on the basis of a protected attribute is
`HS` = 1 (Fortuna & Nunes, 2018). A joke that attacks or demeans no one on that
basis is `HS` = 0.

Set **`HS` = 0** otherwise. In particular:

- Merely mentioning a protected attribute, without attacking, demeaning, or
  expressing hatred toward people on that basis, is `HS` = 0.
- Hostility that is not based on a protected attribute is `HS` = 0.

### 1.2 Abusive language indicator (`AL`)

Set **`AL` = 1** if the post contains abusive language: it is insulting,
demeaning, vulgar, or hostile toward a specific person or group. This includes
general insults, profanity directed at a person, and demeaning mockery of
someone's opinion, intelligence, or behavior.

The first two items correspond to the benchmark's definition (Ibrohim & Budi,
2019: an utterance containing abusive words or phrases conveyed to the
interlocutor). Demeaning mockery counts even when the post contains no crude
word or phrase; the literature treats such mockery as implicit abuse (Waseem et
al., 2017).

Judge `AL` **independently of `HS`**. Do not set `AL` = 0 because the post is
hate speech. A post that attacks a protected group using insults or vulgarity
has `HS` = 1 and `AL` = 1.

Set **`AL` = 0** if the post contains no such abusive language.

### 1.3 Combinations of the two indicators

| `HS` | `AL` | Meaning | Derived `label` |
|---:|---:|---|---|
| 0 | 0 | No abusive language and no attribute-based hatred | `N` |
| 0 | 1 | Abusive language without attribute-based hatred | `AL` |
| 1 | 0 | Attribute-based hatred without abusive language | `HS` |
| 1 | 1 | Attribute-based hatred that also contains abusive language | `HS` |

### 1.4 Derived label and priority rule

The three-class label is **not chosen by annotators**. The pipeline derives it
from the consolidated indicators (Section 3):

1. if `HS` = 1, `label` = `HS`;
2. otherwise, if `AL` = 1, `label` = `AL`;
3. otherwise, `label` = `N`.

| Class code | Raw export value | Agreement-sheet name |
|---|---|---|
| `N` | `neither` | Nonofensif |
| `AL` | `abusive_language` | Bahasa Abusif |
| `HS` | `hate_speech` | Ujaran Kebencian |

This is the same rule used to map the Ibrohim & Budi (2019) benchmark, so both
datasets share one label space. Stage 2 of the pipeline checks that every
stored `label` agrees with the `HS` and `AL` columns under this rule.

**Rationale for the priority rule.** Hate speech is treated as the narrower and
more severe category, so a post that meets the `HS` criteria is classified as
`HS` even when it also contains abusive language. A large share of hate speech
also contains abusive language, so excluding such posts would remove the most
common form of hate speech from the data. The rule is consistent with the
three-class convention of Davidson et al. (2017), in which hate speech targeting
a group is a separate class from offensive language that is not hate speech. The
`HS` = 1, `AL` = 1 combination is kept in the two indicator columns for analysis
but belongs to class `HS` for classification.

**Class meanings (for the derived label).**

- **Neither (`N`):** the post does not insult, demean, attack, or express hatred
  toward any person or group, even once context is considered. Ordinary
  disagreement, criticism of ideas, policies, or public figures without
  personal insult, and neutral commentary all fall here.
- **Abusive language (`AL`):** the post is insulting, demeaning, vulgar, or
  hostile toward a specific person or group, but the hostility is **not** based
  on a protected attribute (`HS` = 0, `AL` = 1).
- **Hate speech (`HS`):** the post meets the `HS` criteria in Section 1.1,
  whether or not it also contains abusive language.

### 1.5 Correspondence with the Chapter II definitions

| Indicator | Definition in Chapter II | Sources | Position of these guidelines |
|---|---|---|---|
| `HS` | Language that attacks or demeans (and, in some definitions, incites hatred or violence against) a group on the basis of specific characteristics; it can be subtle or humorous | Fortuna & Nunes (2018); Davidson et al. (2017); Founta et al. (2018) | Attacking, demeaning, or expressing hatred is enough; incitement is not required. An individual attacked because of group membership counts. Humour does not exempt the post. |
| `AL` | An utterance containing abusive words or phrases conveyed to the interlocutor (an individual or a group), verbally or in writing | Ibrohim & Budi (2019) | Extended here to demeaning mockery that contains no crude word or phrase (implicit abuse, Waseem et al., 2017). The benchmark's `Abusive` label is wording-based, so the two datasets differ on this point (Chapter III, 3.4.3). |

The `AL` definition is narrower than the umbrella sense used by Nobata et al.
(2016, cited in Fortuna & Nunes, 2018), because it does not include hate
speech. Chapter II, Section 2.1.7, explains why the two indicators are judged
independently.

## 2. Context

### 2.1 When is context needed? (`context_needed` = 0 / 1)

Set **`context_needed` = 1** if you cannot confidently make the `HS` and `AL`
judgments using the target post text alone, and had to read one or more parent
messages to resolve any of the following:

- **Ambiguous reference:** who or what "orang seperti kamu," "dia," "itu,"
  etc. actually refers to.
- **Sarcasm/irony:** the literal wording contradicts the apparent intended
  meaning.
- **Coded language/euphemism:** a surface-neutral phrase carries a harmful
  meaning known from the preceding conversation.
- **Escalation:** the post's harmfulness only becomes apparent as part of an
  escalating pattern across the thread.
- **Opinion-attack ambiguity:** whether the post is a general opinion
  statement or a targeted personal attack.
- **Quotation/counter-speech:** whether the post endorses or opposes a quoted or
  reported statement from an earlier message.

Set **`context_needed` = 0** if the target post alone is sufficient to
confidently make the judgments, including posts that are explicitly and
directly worded (no ambiguity to resolve).
### 2.2 Context type (`context_type`, single annotator)

For posts with `context_needed` = 1, a single annotator records the main reason
context was needed, using one of: ambiguous reference, sarcasm/irony, coded
language/euphemism, escalation, opinion-attack ambiguity, quotation/stance, or
other/mixed. Posts with `context_needed` = 0 are coded as *explicit* by
definition. Use the value spellings of the dataset's `context_type` column.
This field is descriptive, serves the qualitative analysis in Chapter IV, and
is not a modelling target.

## 3. Consolidating the three annotators

Each annotator filled in a separate sheet with the `HS`, `AL`, and
`context_needed` values (0 or 1) for every post, working independently. The
three sheets were combined into one agreement sheet with, for each post: the
post ID, the three annotators' `HS`, `AL`, and `context_needed` values, the
final values, the final label, the label status, and the context status.

- **Final values.** Each final indicator value is the majority of the three
  annotators: 3 of 3 agree → status *Bulat* (unanimous); 2 of 3 agree → status
  *Mayoritas* (majority). With a binary value and three annotators a tie is
  impossible, so no adjudication step and no fourth adjudicator is needed.
- **Final label.** The final label is derived in the agreement sheet from the
  *final* `HS` and `AL` values, not from any individual annotator's judgments:
  if final `HS` = 1, "Ujaran Kebencian"; otherwise, if final `AL` = 1,
  "Bahasa Abusif"; otherwise "Nonofensif". This is the rule in Section 1.4.
- **Status columns.** The label status and the context status are recorded in
  separate columns, because they often diverge.
- **Reporting.** Agreement statistics and status counts are results; they are
  reported in Chapter IV, not in Chapter III.

## 4. Target group (descriptive field, single annotator)

Use the following generalized scheme (it applies across all three classes, not
just `HS`, since abusive-language posts can target someone without targeting a
protected attribute):

- `individual` — targets a specific named or clearly identifiable person, not
  on the basis of protected-group membership.
- `protected_group` — targets a group defined by a protected attribute
  (religion, ethnicity/race, gender, disability, etc.). Record which attribute
  in `target_group_attribute`.
- `non_protected_group` — targets a group not defined by a protected attribute
  (e.g., a political party, a fanbase, a profession).
- `institution_policy_idea` — targets an institution, policy, or idea rather
  than a person or group.
- `none` — no identifiable target (typically `N` posts).
- `unclear` — a target exists but cannot be confidently categorized.

These fields do not require a separate Fleiss' kappa; they are descriptive
context for the qualitative analysis in Chapter IV, not modelling targets.
