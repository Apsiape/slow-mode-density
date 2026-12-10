The program for the finite calibrations of Appendix A

glass_check.py recomputes the finite calibrations of the paper, in the five parts that Appendix A describes:

[1] frozen Ising cells: the gaps of 2 x 2 and 3 x 3 cells with free boundary under the heat bath at four temperatures, their fitted slopes against the slope of the cell bound (3.2), the 2 x 2 gap 1 - tanh 2beta, and cells with frozen exterior words;
[2] whole tori: a paramagnetic ring and Ising tori of 2 x 4 and 2 x 5 sites under heat-bath and Metropolis dynamics, with the spectrum of the comparison operator, the comparison of the generator with it, and the information, trace, volume and ceiling bounds at five times;
[3] slow refresh (Proposition 2.4): the ceiling with alpha = 1 is exceeded once the refresh rate is small;
[4] the East model: forced blocks with an illustrative bottleneck, a ring compared with its forced blocks, the exponent inequality of Lemma 6.1 for b* = 64 to 400, and the numbers of Theorem D;
[5] the check register and its weight (Lemma B.4), in exact rational arithmetic.

Most quantities are computed by two engines written separately, which share the model's inputs and the routine that builds the cell projections. Except where Appendix A states exact arithmetic, the computations are in floating point on exact finite state spaces; they check the inequalities, the conventions and the constants of the proofs, not their asymptotic statements, and the program does not check the results imported in the paper. It stops with an error if a check fails. Its complete output is reproduced at the end of Appendix A, with the SHA-256 of this file.

From the repository root, run it on any platform with Python 3.8 or later and numpy installed; it takes about a minute:

    python -I -B paper/programs/glass_check.py

Inside this folder, as Appendix A gives it:

    python -I -B glass_check.py
