# Spec 028: Distillation

A fast v4 student can learn from a trained v4 teacher frame by frame, in addition to CTC on the labels.
`--teacher-checkpoint X.pt` turns it on and `--kd-coef` (default 1.0) weighs it. The term is
`T^2 * KL(teacher || student)` at temperature T = 2, averaged over valid frames, on the final output. The
teacher reads the same augmented images. Without a teacher, training is as before.

Frame distillation needs the same stride and alphabet, which v4.1 and the Spec 025 variants share. A teacher of
another kind (TrOCR) can only give text pseudo-labels, which this spec does not cover.

A checkpoint does not record the number of attention heads, so it is given by `--teacher-nhead` (default 8, as
v4.1 was trained). The trainer prints the teacher's validation CER before it starts: a wrong value shows there.

### SC-028-01 Identical outputs cost nothing
`frame_kd_loss` is zero when student and teacher logits are equal, and positive when they are not.

### SC-028-02 Padding is ignored
Logits at padded steps change neither the loss nor its gradient.

### SC-028-03 The teacher does not learn
No gradient reaches the teacher's logits or weights, and its weights are the same after training.

### SC-028-04 A teacher with another stride or alphabet is refused
A teacher that is not a v4 model, or differs in input height, stride or alphabet, is refused before training.
Logits of different shapes are refused by the loss.

### SC-028-05 A tiny student moves closer to its teacher
Training a small student on the distillation term lowers its divergence from the teacher.

### SC-028-06 The trainer distils when it has a teacher
With `--teacher-checkpoint` the trainer adds the term, logs it per epoch and records the teacher in the
checkpoint. The teacher options are v4 options, and `--kd-coef` without a teacher is refused.
