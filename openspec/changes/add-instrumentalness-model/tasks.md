# Tasks

Groups 1 to 4 do not touch the library. Group 5 starts only after both decisions in 4.4 and 4.5.

## 1. Research and teacher

- [ ] 1.1 Study published instrument recognition from weak labels and small audio networks, including work since 2018; verify that `dev-docs/research/instrumentalness/` holds the report and a source index that says how far each source was read
- [ ] 1.2 Check that the analysis of the labelled tracks is complete; verify that all 643 labels join to tracks with MERT-v2 and CLAP vectors, and list any that do not
- [ ] 1.3 Retrain the teacher on the recomputed vectors with artists kept apart between training and test; verify with a report that compares the old vectors, the recomputed ones, CLAP alone and Sonara's 48-value embedding on one split (the recorded F1 of 86.3 % may come from another split)
- [ ] 1.4 Decide whether the teacher is good enough to label more tracks; verify that the decision and its numbers are in the research findings, and stop for more labels if it is not

## 2. Data

- [ ] 2.1 Fix the exam (the existing 150 random tracks plus 100 reserved by the older classifier's stored scores) and the quick check (200 tracks with confident older scores, half of them without an instrument); verify that the lists are saved and share no track with each other or with the labelled set
- [ ] 2.2 Choose 5000 training tracks with the older scores, without the exam and quick-check tracks and their known artists; verify the counts per score group and zero overlap with both
- [ ] 2.3 Have the owner analyze the training, quick-check and 100 reserved exam tracks, then label only the training tracks with the teacher; verify that every training track has a probability or a recorded reason why not

## 3. Student network

- [ ] 3.1 Write the definition: input, architecture, pooling, training settings and edge cases, each with its published source; verify that no parameter is without a source
- [ ] 3.2 Agree the acceptance rule with the owner before training; verify that it is written in the decision record with its date
- [ ] 3.3 Train on the owner's labels only, and on those plus the teacher's; verify with a comparison on the held-out labelled tracks
- [ ] 3.4 Train on half and on all of the teacher's tracks; verify with a statement of whether more data would help
- [ ] 3.5 Calibrate the chosen network on labelled tracks outside the exam; verify with a table of predicted confidence against observed share
- [ ] 3.6 Run the quick check; verify with a report that lists every missed and falsely found instrument

## 4. Exam and decisions

- [ ] 4.1 Prepare the listening page with present, absent and unsure answers and no model output; verify that it opens every exam track and saves the answers outside the music library
- [ ] 4.2 Have the owner label the exam tracks once; verify that every track has an answer
- [ ] 4.3 Score the student, the teacher and the embedding baseline on both parts separately; verify that the report states pass or fail against the rule from 3.2 and groups the errors by type
- [ ] 4.4 Ask the owner whether to integrate, train further or stop; verify that the decision is recorded, including whether decision 3 now allows this network
- [ ] 4.5 Check the terms of MERT-v2 and CLAP at the source and ask the owner about publishing the weights; verify that the answer is recorded

## 5. Core integration

- [ ] 5.1 Add the weights and the plain Rust forward pass; verify with a unit test that its output matches the training framework on fixed input within a stated tolerance
- [ ] 5.2 Add the opt-in feature, its two fields and `augment` support; verify with unit tests for silence, a short track, a low sample rate and each analysis mode
- [ ] 5.3 Update the module map, the methods page with the network's sources and limits, ADR-002 and `THIRD-PARTY.md`; verify that every statement matches the code
- [ ] 5.4 Confirm that existing values did not move; verify with `cargo test -p sonara --test same_values`, where only the new fields may be added
- [ ] 5.5 Measure analysis time and package size before and after; verify that both meet the rule from 3.2

## 6. Python and user documentation

- [ ] 6.1 Expose both fields and the current version in the bindings and type stubs; verify with the affected files in `tests/python/`, including single and batch analysis of one file
- [ ] 6.2 Document the fields in `docs/result-fields.md`, `docs/python-api.md`, `docs/consumer-contract.md` and `CHANGELOG.md`; verify that the changed Python examples run

## 7. Integration check

- [ ] 7.1 Compare the integrated library with the trained network on the exam tracks; verify that the values agree within the tolerance from 5.1
- [ ] 7.2 Run the project gate once, then the real-track snapshot; verify that both pass and that only the new fields differ
- [ ] 7.3 Update the registry note on removed descriptors, `dev-docs/plans/SONARA_TASKS.md` and the decision record; verify that all three describe the feature the same way
